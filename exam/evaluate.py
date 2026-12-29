"""Score your submission on the public tracks, with the same rules as the final evaluation.

python exam/evaluate.py exam/sample_submission                  # print your scores
python exam/evaluate.py exam/sample_submission --watch s_track   # watch one run
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from pg_tutorial.envs.tracks import TRACK_BUILDERS, fit_track_to_screen
from pg_tutorial.submission import EPISODE_STEPS, NUM_STARTS, AgentError, AgentProcess, run_episode, score_submission

TRAINING_TRACKS = ("oval", "s_track", "rounded_l", "hairpin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder that contains agent.py")
    parser.add_argument("--watch", choices=TRAINING_TRACKS, help="show one run instead of scoring")
    parser.add_argument("--start", type=int, default=0, choices=range(NUM_STARTS), help="starting point for --watch")
    args = parser.parse_args()

    folder = args.folder.resolve()
    if not (folder / "agent.py").is_file():
        parser.error(f"no agent.py in {folder}")
    tracks = {name: fit_track_to_screen(TRACK_BUILDERS[name](), 1000, 800) for name in TRAINING_TRACKS}

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "agent.log"
        try:
            if args.watch:
                agent = AgentProcess(folder, log_path)
                try:
                    agent.wait_until_loaded()
                    run = run_episode(agent, tracks[args.watch], args.start, render_mode="human")
                finally:
                    agent.close()
                print(f"{args.watch}: {run.laps:.2f} laps, {'no crash' if run.survived else 'crashed'}")
                return
            results = score_submission(folder, tracks, log_path)
        except AgentError as exc:
            raise SystemExit(f"Submission failed: {exc}\n\n{log_path.read_text(errors='replace')[-3000:]}") from None

    print(f"Laps covered in {EPISODE_STEPS} steps, {NUM_STARTS} starting points per track\n")
    print(f"{'track':<12}{'mean laps':>10}{'worst':>8}{'no crash':>10}")
    for name, runs in results.items():
        laps = [run.laps for run in runs]
        print(f"{name:<12}{np.mean(laps):>10.2f}{min(laps):>8.2f}{sum(run.survived for run in runs):>7}/{len(runs)}")


if __name__ == "__main__":
    main()
