# SPDX-License-Identifier: Apache-2.0

"""Rich live terminal display for the synchronous FlashSAC runner."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _format_number(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1.0e6:
        return f"{value:.2e}"
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    if abs(value) >= 1.0e-3:
        return f"{value:.4f}"
    return f"{value:.2e}"


def _format_duration(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


@dataclass(slots=True)
class FlashSACLogSnapshot:
    """Everything needed for one terminal refresh."""

    iteration: int
    total_timesteps: int
    fps: int
    replay_size: int
    replay_capacity: int
    completed_episodes: int
    episode_reward: float
    episode_style_reward: float
    episode_length: float
    step_env_reward: float
    step_style_reward: float
    step_weighted_style_reward: float
    step_combined_reward: float
    collection_time: float
    learning_time: float
    metrics: dict[str, float] = field(default_factory=dict)
    reward_terms: dict[str, float] = field(default_factory=dict)


class FlashSACLiveLogger:
    """Render FlashSAC metrics in place, with a plain-text fallback."""

    def __init__(
        self,
        *,
        max_iterations: int,
        num_envs: int,
        env_name: str,
        amp_reward_coef: float,
        amp_enabled: bool = True,
        enabled: bool = True,
        refresh_per_second: float = 4.0,
        alternate_screen: bool = True,
    ) -> None:
        self.max_iterations = max_iterations
        self.num_envs = num_envs
        self.env_name = env_name
        self.amp_reward_coef = amp_reward_coef
        self.amp_enabled = amp_enabled
        self.refresh_per_second = max(float(refresh_per_second), 0.1)
        self.alternate_screen = bool(alternate_screen)
        self.console = Console()
        self.live_enabled = bool(enabled and self.console.is_terminal and sys.stdout.isatty())
        self._live: Live | None = None
        self._snapshot: FlashSACLogSnapshot | None = None
        self._latest_metrics: dict[str, float] = {}
        self._start_time = 0.0
        self._start_iteration = 0
        self._last_refresh_time: float | None = None

    def start(self, *, start_iteration: int = 0, max_iterations: int | None = None) -> None:
        self._start_iteration = start_iteration
        if max_iterations is not None:
            self.max_iterations = max_iterations
        self._start_time = time.monotonic()
        if not self.live_enabled or self._live is not None:
            return
        self._live = Live(
            self._build_display(),
            console=self.console,
            screen=self.alternate_screen,
            auto_refresh=False,
            refresh_per_second=self.refresh_per_second,
            transient=False,
            vertical_overflow="crop",
        )
        self._live.start(refresh=True)

    def update(self, snapshot: FlashSACLogSnapshot, *, print_fallback: bool) -> None:
        if snapshot.metrics:
            self._latest_metrics.update(snapshot.metrics)
        snapshot.metrics = dict(self._latest_metrics)
        self._snapshot = snapshot
        if not self.live_enabled:
            if print_fallback:
                self._print_fallback(snapshot)
            return

        now = time.monotonic()
        min_interval = 1.0 / self.refresh_per_second
        if self._last_refresh_time is not None and now - self._last_refresh_time < min_interval:
            return
        self._last_refresh_time = now
        if self._live is not None:
            self._live.update(self._build_display(), refresh=True)

    def stop(self) -> None:
        if self._live is None:
            return
        self._live.update(self._build_display(), refresh=True)
        self._live.stop()
        self._live = None
        self._last_refresh_time = None
        if self.alternate_screen and self._snapshot is not None:
            self._print_fallback(self._snapshot)

    def _elapsed(self) -> float:
        return time.monotonic() - self._start_time if self._start_time else 0.0

    def _eta(self, snapshot: FlashSACLogSnapshot) -> str:
        completed = snapshot.iteration - self._start_iteration
        if completed <= 0:
            return ""
        remaining = max(self.max_iterations - snapshot.iteration, 0)
        return _format_duration(self._elapsed() / completed * remaining)

    def _build_display(self) -> Panel:
        snapshot = self._snapshot
        if snapshot is None:
            return Panel(
                Text("Initializing environment and replay buffer...", style="dim"),
                title="[bold]FlashSAC Training[/]",
                border_style="bright_blue",
            )

        header = Text(no_wrap=True, overflow="ellipsis")
        header.append(" FlashSAC", style="bold cyan")
        header.append(" | ", style="dim")
        header.append(self.env_name, style="bold white")
        header.append(" | ", style="dim")
        header.append(f"iter {snapshot.iteration}/{self.max_iterations}", style="yellow")
        header.append(" | ", style="dim")
        header.append(f"time {_format_duration(self._elapsed())}", style="green")
        eta = self._eta(snapshot)
        if eta:
            header.append(" | ", style="dim")
            header.append(f"ETA {eta}", style="bold magenta")

        rewards = self._build_reward_summary(snapshot)
        metrics = self._build_metrics_table(snapshot.metrics)
        reward_terms = self._build_reward_terms_table(snapshot.reward_terms)
        center = Table.grid(expand=True)
        metrics_width = min(30, max(24, self.console.width // 4))
        center.add_column(width=metrics_width)
        center.add_column(width=2)
        center.add_column(ratio=1)
        center.add_row(metrics, "", reward_terms)

        return Panel(
            Group(header, rewards, center, self._build_system_table(snapshot)),
            title=(
                "[bold]FlashSAC + WASABI Live Training[/]"
                if self.amp_enabled
                else "[bold]FlashSAC Live Training[/]"
            ),
            border_style="bright_blue",
            padding=(0, 1),
        )

    def _build_reward_summary(self, snapshot: FlashSACLogSnapshot) -> Table:
        table = Table(
            box=box.SIMPLE_HEAVY,
            show_header=True,
            show_edge=False,
            expand=True,
            pad_edge=False,
            header_style="bold green",
        )
        table.add_column("Step rewards (mean across envs)", no_wrap=True, overflow="ellipsis")
        table.add_column("Value", justify="right", width=10, no_wrap=True)
        table.add_column("Episode window (last 100 completed)", no_wrap=True, overflow="ellipsis")
        table.add_column("Value", justify="right", width=10, no_wrap=True)
        table.add_row(
            "Combined",
            self._colored_reward(snapshot.step_combined_reward),
            "Combined return",
            self._colored_reward(snapshot.episode_reward),
        )
        if self.amp_enabled:
            table.add_row(
                "Environment",
                self._colored_reward(snapshot.step_env_reward),
                "Raw style return",
                self._colored_reward(snapshot.episode_style_reward),
            )
            table.add_row(
                "Raw WASABI style",
                self._colored_reward(snapshot.step_style_reward),
                "Episode length",
                f"{snapshot.episode_length:.1f}",
            )
            table.add_row(
                f"Weighted style (x{self.amp_reward_coef:g})",
                self._colored_reward(snapshot.step_weighted_style_reward),
                "Completed episodes",
                f"{snapshot.completed_episodes:,}",
            )
        else:
            table.add_row(
                "Environment",
                self._colored_reward(snapshot.step_env_reward),
                "Episode length",
                f"{snapshot.episode_length:.1f}",
            )
            table.add_row(
                "Style reward",
                "[dim]disabled[/]",
                "Completed episodes",
                f"{snapshot.completed_episodes:,}",
            )
        return table

    def _build_metrics_table(self, metrics: dict[str, float]) -> Table:
        table = Table(
            box=box.SIMPLE_HEAVY,
            show_header=True,
            show_edge=False,
            expand=True,
            pad_edge=False,
            header_style="bold cyan",
        )
        table.add_column(
            "FlashSAC / WASABI" if self.amp_enabled else "FlashSAC",
            no_wrap=True,
            overflow="ellipsis",
        )
        table.add_column("Value", justify="right", width=8, no_wrap=True)
        if not metrics:
            table.add_row("[dim]Waiting for replay warm-up...[/]", "")
            return table
        for key, value in metrics.items():
            label = key.replace("discriminator_", "disc ").replace("_", " ").title()
            table.add_row(label, _format_number(value))
        return table

    def _build_reward_terms_table(self, reward_terms: dict[str, float]) -> Table:
        table = Table(
            box=box.SIMPLE_HEAVY,
            show_header=True,
            show_edge=False,
            expand=True,
            pad_edge=False,
            header_style="bold green",
        )
        max_pairs_for_width = 4 if self.console.width >= 112 else 3 if self.console.width >= 88 else 2
        target_rows = max(self.console.height - 16, 8)
        pairs_for_height = math.ceil(max(len(reward_terms), 1) / target_rows)
        pair_count = min(max(pairs_for_height, 2), max_pairs_for_width)
        for _ in range(pair_count):
            table.add_column("Reward term / step", ratio=1, no_wrap=True, overflow="ellipsis")
            table.add_column("Mean", justify="right", width=8, no_wrap=True)
        if not reward_terms:
            table.add_row("[dim]No term data available[/]", "", *([""] * (2 * pair_count - 2)))
            return table

        items = list(reward_terms.items())
        row_count = math.ceil(len(items) / pair_count)
        for row_index in range(row_count):
            row: list[str] = []
            for pair_index in range(pair_count):
                item_index = row_index + pair_index * row_count
                if item_index < len(items):
                    name, value = items[item_index]
                    row.extend([self._term_label(name), self._colored_reward(value)])
                else:
                    row.extend(["", ""])
            table.add_row(*row)
        return table

    def _build_system_table(self, snapshot: FlashSACLogSnapshot) -> Table:
        replay_percent = 100.0 * snapshot.replay_size / max(snapshot.replay_capacity, 1)
        table = Table.grid(expand=True, padding=(0, 1))
        for justify in ("left", "right", "left", "right", "left", "right"):
            table.add_column(justify=justify)
        table.add_row(
            "FPS", f"[bold green]{snapshot.fps:,}[/]",
            "Collect", f"{snapshot.collection_time * 1000:.1f}ms",
            "Learn", f"{snapshot.learning_time * 1000:.1f}ms",
        )
        table.add_row(
            "Replay", f"{snapshot.replay_size:,}/{snapshot.replay_capacity:,} ({replay_percent:.0f}%)",
            "Env steps", f"{snapshot.total_timesteps:,}",
            "Envs", f"{self.num_envs:,}",
        )
        return table

    @staticmethod
    def _term_label(name: str) -> str:
        group, separator, term = name.partition("/")
        display = term if separator else group
        return display.replace("_", " ")

    @staticmethod
    def _colored_reward(value: float) -> str:
        color = "green" if value > 0 else "red" if value < 0 else "dim"
        return f"[{color}]{value:+.4f}[/]"

    @staticmethod
    def _print_fallback(snapshot: FlashSACLogSnapshot) -> None:
        print(
            f"[FlashSAC] iter {snapshot.iteration:6d} | fps {snapshot.fps:6d} | "
            f"replay {snapshot.replay_size:7d}/{snapshot.replay_capacity} | "
            f"step {snapshot.step_combined_reward:8.4f} "
            f"(env {snapshot.step_env_reward:8.4f}, style {snapshot.step_weighted_style_reward:7.4f}) | "
            f"episode {snapshot.episode_reward:8.3f} | len {snapshot.episode_length:6.1f} | "
            f"collect {snapshot.collection_time:.3f}s | learn {snapshot.learning_time:.3f}s"
        )
