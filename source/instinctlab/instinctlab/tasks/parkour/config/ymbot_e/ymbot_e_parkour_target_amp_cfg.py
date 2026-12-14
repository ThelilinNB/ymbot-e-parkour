"""Independent AMP/WASABI parkour task for the 12-DoF YmbotE.

This module intentionally does not modify the original YmbotE PPO task.  The
policy and critic observations stay identical to that task so an existing PPO
checkpoint can be used as a warm start.  AMP sees only the floating base state
and the twelve actuated leg joints; the extra upper-body columns stored in the
retargeted motion file are never loaded.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import torch

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import instinctlab.tasks.parkour.mdp as mdp
from instinctlab.assets.ymbot_e import (
    YMBOT_E_12DOF_JOINT_NAMES,
    YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD,
    YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD,
    YMBOT_E_KNEE_TARGET_LIMIT_RAD,
)
from instinctlab.motion_reference import MotionReferenceManagerCfg
from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg as AmassMotionCfgBase
from instinctlab.motion_reference.motion_reference_manager import MotionReferenceManager
from instinctlab.motion_reference.utils import motion_interpolate_bilinear
from instinctlab.tasks.parkour.config.parkour_env_cfg import EventCfg, ObservationsCfg
from instinctlab.utils.noise import NdpDepthDropoutNoiseCfg, TransientOcclusionNoiseCfg

from .ymbot_e_parkour_target_ppo_cfg import YmbotEParkourEnvCfg, YmbotEParkourEnvCfg_PLAY


# Reference resources included in this local checkout; paths can be overridden.
PROJECT_ROOT = Path(__file__).resolve().parents[7]
MOTION_DATA_DIR = Path(os.environ.get("YMBOT_MOTION_DIR", PROJECT_ROOT / "data/motions")).expanduser().resolve()
MOTION_SELECTION_FILE = MOTION_DATA_DIR / "yme_parkour_motion_without_run.yaml"
GEMINI2_NDP_CHECKPOINT = Path(os.environ.get("YMBOT_NDP_CHECKPOINT", PROJECT_ROOT / "data/ndp_unet_joint_replay.pt")).expanduser().resolve()
GEMINI2_NDP_CHECKPOINT_SHA256 = "e27781a0c73ad1b8171cee6432e9f6d3e7cfcddb0825c458df72b4b729f6873c"

YMBOT_E_SYMMETRIC_AUGMENTATION_JOINT_MAPPING = [
    6, 7, 8, 9, 10, 11,  # left leg <- right leg
    0, 1, 2, 3, 4, 5,  # right leg <- left leg
]
# Mirror about the sagittal (x-z) plane.  Use the following leg-joint
# convention: pitch/knee are preserved while roll and yaw are negated.
YMBOT_E_SYMMETRIC_AUGMENTATION_JOINT_REVERSE_BUF = [
    1, -1, -1, 1, 1, -1,
    1, -1, -1, 1, 1, -1,
]
YMBOT_E_AMP_RESET_JOINT_LOWER_BOUNDS = [
    -float("inf"), -float("inf"), -float("inf"), -YMBOT_E_KNEE_TARGET_LIMIT_RAD,
    -YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD, -YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD,
] * 2
YMBOT_E_AMP_RESET_JOINT_UPPER_BOUNDS = [
    float("inf"), float("inf"), float("inf"), YMBOT_E_KNEE_TARGET_LIMIT_RAD,
    YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD, YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD,
] * 2


def _canonical_ymbot_e_joint_name(joint_name: str) -> str:
    """Remove importer prefixes while retaining the YmbotE joint semantics.

    The source URDF uses names such as ``0_left_hip_pitch_joint``.  Isaac's
    generated USD currently exposes them as ``a__left_hip_pitch_joint``, while
    the retargeted NPZ uses ``left_hip_pitch_joint``.  Matching from the side
    marker makes the loader independent of those importer-specific prefixes.
    """

    for side_marker in ("left_", "right_"):
        marker_index = joint_name.find(side_marker)
        if marker_index >= 0:
            return joint_name[marker_index:]
    return joint_name


class YmbotEJointOnlyAmassMotion(AmassMotion):
    """AMASS loader that selects exactly the twelve YmbotE leg joints."""

    def _read_retargetted_motion_file(self, filepath: str):
        raw_data = np.load(filepath, mmap_mode="r", allow_pickle=True)
        framerate = raw_data["framerate"].item()
        joint_names = raw_data["joint_names"]
        if not isinstance(joint_names, list):
            joint_names = joint_names.tolist()

        if len(self.isaac_joint_names) != 12:
            raise RuntimeError(
                "YmbotE AMP requires a 12-DoF articulation, but Isaac exposed "
                f"{len(self.isaac_joint_names)} joints: {self.isaac_joint_names}"
            )

        canonical_isaac_joint_names = [
            _canonical_ymbot_e_joint_name(joint_name) for joint_name in self.isaac_joint_names
        ]
        expected_leg_joint_names = [
            _canonical_ymbot_e_joint_name(joint_name) for joint_name in YMBOT_E_12DOF_JOINT_NAMES
        ]
        if set(canonical_isaac_joint_names) != set(expected_leg_joint_names):
            raise RuntimeError(
                "YmbotE AMP only accepts the configured twelve leg joints. "
                f"Isaac exposed: {canonical_isaac_joint_names}; expected: {expected_leg_joint_names}"
            )

        motion_joint_index: dict[str, int] = {}
        for index, joint_name in enumerate(joint_names):
            canonical_name = _canonical_ymbot_e_joint_name(str(joint_name))
            if canonical_name in motion_joint_index:
                raise RuntimeError(f"Duplicate YmbotE motion joint name after canonicalization: {canonical_name}")
            motion_joint_index[canonical_name] = index

        selected_indices: list[int] = []
        missing_joint_names: list[str] = []
        for canonical_name in canonical_isaac_joint_names:
            if canonical_name not in motion_joint_index:
                missing_joint_names.append(canonical_name)
            else:
                selected_indices.append(motion_joint_index[canonical_name])
        if missing_joint_names:
            raise RuntimeError(
                "The YmbotE motion file is missing required leg joints: "
                f"{missing_joint_names}. Available joints: {joint_names}"
            )

        joint_pos = torch.as_tensor(raw_data["joint_pos"], device=self.buffer_device, dtype=torch.float)
        # This selection is the hard boundary that drops all waist/arm columns.
        joint_pos = joint_pos[:, selected_indices]
        if self.cfg.clip_joint_ref_to_robot_limits:
            # Clamp before velocity estimation/packing so both the AMP pose and
            # its derived joint velocity remain consistent with the safe range.
            safe_reference_limits = {
                "_knee_joint": self.cfg.knee_target_limit_rad,
                "_ankle_pitch_joint": self.cfg.ankle_pitch_target_limit_rad,
                "_ankle_roll_joint": self.cfg.ankle_roll_target_limit_rad,
            }
            for joint_suffix, target_limit_rad in safe_reference_limits.items():
                joint_indices = [
                    index
                    for index, joint_name in enumerate(canonical_isaac_joint_names)
                    if joint_name.endswith(joint_suffix)
                ]
                joint_pos[:, joint_indices] = joint_pos[:, joint_indices].clamp(
                    min=-target_limit_rad,
                    max=target_limit_rad,
                )
        root_trans = torch.as_tensor(raw_data["base_pos_w"], device=self.buffer_device, dtype=torch.float)
        root_quat = torch.as_tensor(raw_data["base_quat_w"], device=self.buffer_device, dtype=torch.float)
        return self._pack_retargetted_motion_sequence(root_trans, root_quat, joint_pos, framerate)

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer) -> None:
        """Loop the short walking clip instead of holding its final pose.

        The current reference is only about 6.7 seconds long while a parkour
        episode lasts 20 seconds.  The shared AMASS loader clamps out-of-range
        samples to the final frame, which would make most expert samples look
        stationary.  Wrapping is safe for this discriminator because it does
        not consume world root position or link position.
        """

        if len(env_ids) == 0:
            return
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)
        motion_ids = self._assigned_env_motion_selection[assigned_ids]
        # Use the final valid frame time rather than N / fps so round() in the
        # shared loader cannot produce the out-of-range frame index N.
        loop_duration_s = (
            (self._all_motion_sequences.buffer_length[motion_ids] - 1)
            / self._all_motion_sequences.framerate[motion_ids]
        ).unsqueeze(-1)
        start_time_s = self._motion_buffer_start_time_s[assigned_ids].unsqueeze(-1)
        wrapped_time_s = torch.remainder(
            start_time_s + sample_timestamp.to(self.buffer_device),
            loop_duration_s,
        )
        # The parent adds start_time_s internally, hence convert the wrapped
        # absolute clip time back to its expected episode-relative timestamp.
        wrapped_sample_timestamp = wrapped_time_s - start_time_s
        super().fill_motion_data(env_ids, wrapped_sample_timestamp, env_origins, data_buffer)


class YmbotEJointOnlyMotionReferenceManager(MotionReferenceManager):
    """Motion manager without link FK, since the discriminator is joint-only."""

    def target_link_pose_forward_kinematics(self, joint_pos: torch.Tensor) -> torch.Tensor:
        # AmassMotion always asks for link poses while packing a clip.  An empty
        # tensor keeps the shared packing path valid without parsing the YmbotE
        # URDF or introducing upper-body/link tracking into AMP.
        return joint_pos.new_zeros((joint_pos.shape[0], 0, 7))


@configclass
class YmbotEAmassMotionCfg(AmassMotionCfgBase):
    """Reference-motion source used only by the independent YmbotE AMP task."""

    class_type = YmbotEJointOnlyAmassMotion
    # Preserve the expert pose and its derived velocity.  The
    # prior clipping flattened the stair clip's ankle swing phase.
    clip_joint_ref_to_robot_limits = False
    knee_target_limit_rad: float = YMBOT_E_KNEE_TARGET_LIMIT_RAD
    ankle_pitch_target_limit_rad: float = YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD
    ankle_roll_target_limit_rad: float = YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD
    path = str(MOTION_DATA_DIR)
    retargetting_func = None
    filtered_motion_selection_filepath = str(MOTION_SELECTION_FILE)
    motion_start_from_middle_range = [0.0, 0.9]
    # Reference-pose resets require a small clearance from terrain, when resetting.
    # This joint-only manager intentionally has no FK links, so it
    # cannot use AmassMotion's link-minimum ground correction.
    motion_start_height_offset = 0.03
    ensure_link_below_zero_ground = False
    buffer_device = "output_device"
    motion_interpolate_func = motion_interpolate_bilinear
    motion_target_framerate = 50.0
    velocity_estimation_method = "frontward"


YMBOT_E_MOTION_REFERENCE_CFG = MotionReferenceManagerCfg(
    class_type=YmbotEJointOnlyMotionReferenceManager,
    # The generated YmbotE articulation root is pelvis.
    prim_path="{ENV_REGEX_NS}/Robot/pelvis",
    # No links are tracked by AMP.  Avoiding FK also isolates this task from
    # URDF/USD importer name prefixes such as 0_ and a__.
    robot_model_path=None,
    reference_prim_path=None,
    link_of_interests=[],
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=10,
    motion_buffers={"walk": YmbotEAmassMotionCfg()},
    symmetric_augmentation_joint_mapping=YMBOT_E_SYMMETRIC_AUGMENTATION_JOINT_MAPPING,
    symmetric_augmentation_joint_reverse_buf=YMBOT_E_SYMMETRIC_AUGMENTATION_JOINT_REVERSE_BUF,
    mp_split_method="Even",
)


@configclass
class YmbotEAmpEventCfg(EventCfg):
    """Parkour events with reference-pose resets."""

    match_motion_ref_with_scene = EventTermCfg(
        func=mdp.match_motion_ref_with_scene,
        mode="startup",
        params={"motion_ref_cfg": SceneEntityCfg("motion_reference")},
    )

    # Reset directly into randomly sampled reference poses.  Use
    # zero reference velocities to avoid an impulsive PhysX contact at reset.
    reset_base = EventTermCfg(
        func=mdp.reset_robot_state_by_reference,
        mode="reset",
        params={
            "motion_ref_cfg": SceneEntityCfg("motion_reference"),
            "asset_cfg": SceneEntityCfg("robot"),
            "position_offset": [0.0, 0.0, 0.02],
            "dof_vel_ratio": 0.0,
            "base_lin_vel_ratio": 0.0,
            "base_ang_vel_ratio": 0.0,
            "randomize_pose_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (0.0, 0.03),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.2, 0.2),
            },
            "randomize_velocity_range": {},
            "randomize_joint_pos_range": (0.0, 0.0),
            # Expert samples stay unclipped for AMP.  Clamp only the physical
            # reset pose so source frames outside YmbotE's safe ankle envelope
            # cannot terminate an episode immediately.
            "reset_joint_pos_bounds": (
                YMBOT_E_AMP_RESET_JOINT_LOWER_BOUNDS,
                YMBOT_E_AMP_RESET_JOINT_UPPER_BOUNDS,
            ),
        },
    )
    # reset_base above writes the complete joint state from the reference.
    reset_robot_joints = None


def _amp_policy_observations() -> ObservationsCfg.AmpPolicyStateObsCfg:
    observations = ObservationsCfg.AmpPolicyStateObsCfg()
    leg_cfg = SceneEntityCfg(
        "robot",
        joint_names=YMBOT_E_12DOF_JOINT_NAMES,
        preserve_order=True,
    )
    observations.joint_pos_rel.params["asset_cfg"] = leg_cfg
    observations.joint_vel.params["asset_cfg"] = copy.deepcopy(leg_cfg)
    return observations


def _amp_reference_observations() -> ObservationsCfg.AmpReferenceStateObsCfg:
    observations = ObservationsCfg.AmpReferenceStateObsCfg()
    leg_cfg = SceneEntityCfg(
        "motion_reference",
        joint_names=YMBOT_E_12DOF_JOINT_NAMES,
        preserve_order=True,
    )
    observations.joint_pos_rel.params["asset_cfg"] = leg_cfg
    observations.joint_vel.params["asset_cfg"] = copy.deepcopy(leg_cfg)
    return observations


def _enable_joint_only_amp(env_cfg: YmbotEParkourEnvCfg | YmbotEParkourEnvCfg_PLAY) -> None:
    """Enable AMP after the parent PPO config deliberately disabled it."""

    env_cfg.scene.motion_reference = copy.deepcopy(YMBOT_E_MOTION_REFERENCE_CFG)
    env_cfg.observations.amp_policy = _amp_policy_observations()
    env_cfg.observations.amp_reference = _amp_reference_observations()


def _enable_gemini2_visual_robustness(
    env_cfg: YmbotEParkourEnvCfg | YmbotEParkourEnvCfg_PLAY,
    *,
    training: bool,
) -> None:
    """Prepend learned Gemini2 NDP and camera-only transient occlusions.

    Both transforms run on the native 36x64 metric depth before the inherited
    crop/blur/normalization pipeline.  They preserve the final 8x18x32 policy
    observation shape, so existing YmbotE AMP checkpoints remain loadable.
    """

    inherited_pipeline = dict(env_cfg.scene.camera.noise_pipeline)
    env_cfg.scene.camera.noise_pipeline = {
        "gemini2_learned_ndp": NdpDepthDropoutNoiseCfg(
            checkpoint_path=str(GEMINI2_NDP_CHECKPOINT),
            checkpoint_sha256=GEMINI2_NDP_CHECKPOINT_SHA256,
            input_height=36,
            input_width=64,
            min_depth_m=0.0,
            max_depth_m=2.5,
            probability_calibration="undo_pos_weight",
            sample_mode="bernoulli",
            probability_scale=1.0,
            warmup_steps=250 if training else 0,
            ramp_steps=25_000 if training else 0,
            max_batch_size=1024,
            inference_interval=5,
            use_amp=True,
        ),
        # Perception-only augmentation: it changes the depth image but creates
        # no collision geometry.  It is meant to teach recovery from a moving
        # transparent-bag-like dropout, not to ignore physical obstacles.
        "transient_bag_like_occlusion": TransientOcclusionNoiseCfg(
            start_probability=0.003,
            warmup_steps=5_000 if training else 0,
            ramp_steps=50_000 if training else 0,
            duration_frames_range=(15, 75),
            cooldown_frames_range=(30, 150),
            center_x_range=(0.15, 0.85),
            center_y_range=(0.15, 0.85),
            radius_x_range=(0.10, 0.35),
            radius_y_range=(0.12, 0.50),
            velocity_x_range=(-0.006, 0.006),
            velocity_y_range=(-0.004, 0.004),
            skew_range=(-0.35, 0.35),
            irregularity_range=(0.05, 0.25),
        ),
        **inherited_pipeline,
    }


@configclass
class YmbotEParkourAmpEnvCfg(YmbotEParkourEnvCfg):
    """Training configuration for the isolated YmbotE joint-only AMP task."""

    events: YmbotEAmpEventCfg = YmbotEAmpEventCfg()

    def __post_init__(self):
        super().__post_init__()
        _enable_joint_only_amp(self)
        _enable_gemini2_visual_robustness(self, training=True)
        # Scratch FlashSAC must first solve the easiest instance of every
        # terrain type.  Starting randomly at levels 0--5 filled replay with
        # unrecoverable stair failures before the visual policy could learn.
        self.scene.terrain.max_init_terrain_level = 0
        # Low stair commands start at 0.16 m/s.  The inherited 0.30 threshold
        # did not penalize standing still for a large part of that range.
        self.rewards.rewards.dont_wait.weight = -1.0
        self.rewards.rewards.dont_wait.params["command_threshold"] = 0.12
        # Make actual uphill progress and swing-foot lifting competitive with the
        # always-on survival reward, without changing flat/downhill behavior.
        self.rewards.rewards.adaptive_uphill_swing_clearance.weight = 2.0
        self.rewards.rewards.uphill_forward_foot_placement.weight = 1.5
        self.rewards.rewards.uphill_trailing_foot_swing.weight = 1.5
        self.rewards.rewards.uphill_stalled_foothold_penalty.weight = -1.0
        self.rewards.rewards.uphill_base_lift.weight = 1.0
        self.rewards.rewards.uphill_forward_progress.weight = 1.5
        # Velocity-only promotion advanced the zeta=1 FlashSAC policy from
        # terrain level 1 to 3 roughly 6k iterations earlier, even when the
        # robot fell soon after briefly tracking its command.  Require robust
        # survival before promotion and demote short failed episodes so the
        # policy can consolidate ankle-safe behavior at each difficulty.
        self.curriculum.terrain_levels.params.update(
            {
                "min_episode_fraction_for_move_up": 0.8,
                "max_episode_fraction_for_move_down": 0.5,
                # Tracking error alone is too permissive for 0.16--0.45 m/s
                # stair commands: a stationary survivor can exceed the old
                # exponential-score threshold.  Require real episode-average
                # forward motion before increasing terrain difficulty.
                "min_forward_progress_ratio_for_move_up": 0.6,
            }
        )


@configclass
class YmbotEParkourAmpEnvCfg_PLAY(YmbotEParkourEnvCfg_PLAY):
    """Small play configuration for the isolated YmbotE AMP task."""

    events: YmbotEAmpEventCfg = YmbotEAmpEventCfg()

    def __post_init__(self):
        super().__post_init__()
        _enable_joint_only_amp(self)
        _enable_gemini2_visual_robustness(self, training=False)
