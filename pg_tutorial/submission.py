"""Load and score exam submissions.

A submission is a folder with an ``agent.py`` that defines a class ``Agent``::

    class Agent:
        def __init__(self): ...   # load the model; the working directory is this folder
        def act(self, obs): ...   # raw 12-D observation -> 2 wheel commands in [-1, 1]
        def reset(self): ...      # optional, called before every run

The agent runs in its own process and only ever receives observations.
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from pg_tutorial.envs.drift import LineFollowerDriftEnv

# Exam physics: the same as LineFollowerRacingCustom-v0. The reward does not affect the score.
ENV_KWARGS: dict[str, Any] = {"lateral_grip": 0.85, "yaw_damping": 0.3, "reward_mode": "racingv2"}
EPISODE_STEPS = 1000
NUM_STARTS = 10  # starting points, evenly spaced around each track
LOAD_TIMEOUT = 60.0  # seconds to import agent.py and build Agent()
ACT_TIMEOUT = 2.0  # seconds for a single act() or reset() call


class AgentError(Exception):
    """The submission is broken: it raised, hung, or returned something invalid."""


class RunResult(NamedTuple):
    laps: float  # distance covered, in laps
    survived: bool  # True if the car was still on the track after EPISODE_STEPS


class AgentProcess:
    """Talks to a student agent that lives in a separate process."""

    def __init__(self, folder: Path, log_path: Path) -> None:
        env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
        env |= {"OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        with open(log_path, "wb") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).with_name("agent_worker.py"))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                cwd=folder,
                env=env,
                bufsize=0,
                start_new_session=True,
            )

    def _read(self, size: int, timeout: float) -> bytes:
        assert self.process.stdout is not None
        deadline, data = time.monotonic() + timeout, b""
        while len(data) < size:
            ready, _, _ = select.select([self.process.stdout], [], [], max(deadline - time.monotonic(), 0.0))
            if not ready:
                raise AgentError(f"no answer within {timeout:.0f}s")
            chunk = self.process.stdout.read(size - len(data))
            if not chunk:
                raise AgentError("agent crashed, see its log")
            data += chunk
        return data

    def _send(self, data: bytes) -> None:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(data)
        except BrokenPipeError as exc:
            raise AgentError("agent crashed, see its log") from exc

    def wait_until_loaded(self) -> None:
        self._read(1, LOAD_TIMEOUT)

    def reset(self) -> None:
        self._send(b"R")
        self._read(1, ACT_TIMEOUT)

    def act(self, obs: NDArray[np.float32]) -> NDArray[np.float32]:
        self._send(b"A" + np.asarray(obs, dtype=np.float32).tobytes())
        return np.frombuffer(self._read(8, ACT_TIMEOUT), dtype=np.float32)

    def close(self) -> None:
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # already gone
        self.process.wait()


def run_episode(agent: AgentProcess, waypoints: NDArray[np.float64], start: int, render_mode: str | None = None) -> RunResult:
    """Drive one run from starting point number *start* (0 to NUM_STARTS - 1)."""
    # The env always starts at waypoint 0, so rotate the track to move the start.
    offset = start * len(waypoints) // NUM_STARTS
    env = LineFollowerDriftEnv(
        track_waypoints=np.roll(waypoints, -offset, axis=0),
        max_episode_steps=EPISODE_STEPS,
        render_mode=render_mode,
        **ENV_KWARGS,
    )
    agent.reset()
    obs, info = env.reset(seed=start)
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(agent.act(obs))
        env.render()
    env.close()
    return RunResult(laps=max(info["total_progress"], 0) / len(waypoints), survived=not terminated)


def score_submission(folder: Path, tracks: Mapping[str, NDArray[np.float64]], log_path: Path) -> dict[str, list[RunResult]]:
    """Run a submission from every starting point of every track.

    Raises AgentError if the submission is broken. What the agent prints goes to *log_path*.
    """
    agent = AgentProcess(folder, log_path)
    try:
        agent.wait_until_loaded()
        return {name: [run_episode(agent, track, start) for start in range(NUM_STARTS)] for name, track in tracks.items()}
    finally:
        agent.close()
