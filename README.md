# Autonomous Driving project

This is the repository for the Autonomous Driving project of the Reinforcement Learning 2026/2027 course.

Train a **single agent** that drives a car as fast as possible without leaving the road, on tracks it has never seen.

You train on four public tracks. We then run your agent on **hidden tracks** that are never published, and rank all the agents on a [leaderboard](https://mcederle99.github.io/rl-racing-project/).

## The task

- **Training tracks:** `oval`, `s_track`, `rounded_l`, `hairpin`.
- **Hidden tracks:** several, from easy to hard. They can have tighter corners than the public ones. Their waypoints are about 7 px apart, similar to the public tracks.

| `oval` | `s_track` |
|:---:|:---:|
| <img src="exam/images/oval.gif" width="360" alt="A car driving one lap of the oval track"> | <img src="exam/images/s_track.gif" width="360" alt="A car driving one lap of the s_track track"> |
| **`rounded_l`** | **`hairpin`** |
| <img src="exam/images/rounded_l.gif" width="360" alt="A car driving one lap of the rounded_l track"> | <img src="exam/images/hairpin.gif" width="360" alt="A car driving one lap of the hairpin track"> |

Use the environment `LineFollowerRacingCustom-v0` with its default physics:

```python
import gymnasium as gym
import pg_tutorial  # registers the environments

env = gym.make("LineFollowerRacingCustom-v0", track_name="s_track")
```

**Action:** left and right wheel command, each in [-1, 1].

**Observation:** 12 numbers with very different scales... (Hint: you may try normalising them).

| Index | Meaning |
|---|---|
| 0, 1 | lateral error (px) and heading error (rad) |
| 2, 3 | their time derivatives |
| 4, 5 | forward and angular velocity, computed from the wheel speeds |
| 6, 7 | left and right wheel speed |
| 8 | track curvature at the car |
| 9, 10, 11 | lateral error relative to the track 2, 8 and 16 waypoints ahead |

The car can slide, and the slip is not part of the observation.

## Scoring

The score is the number of **laps covered in 1000 steps** (about 33 s), averaged over all the hidden tracks and 10 starting points on each. A crash (leaving the road, turning around or moving backwards) ends the run, but the distance already covered counts. The reward plays no role in the score.

## Rules

**You may** change the reward, the algorithm, the network, and how you train: curriculum, starting points, noise...

**You may not**
- change the physics or the observations that the final agent receives (processing them inside your agent, or keeping a history, is fine);
- use more than one model, or code that recognises a track and switches behaviour;
- use a policy with more than **100,000 parameters** (networks used only in training, such as critics, do not count);
- train on different tracks than the four shown above.

## What to do

1. **Baseline.** Design a baseline not RL-related. It's not supposed to be optimal, just reasonable.
2. **Your RL strategy.** This is the core part of the project: implement your RL-based solution. Start from a deep RL algorithm (for example A2C, PPO or SAC) and train a first agent. Then you can start experimenting more advanced strategies in order to improve the performances. PyTorch is fine; ready-made RL algorithms are not (e.g., you cannot use the algorithms implemented in StableBaselines).
3. **Write the report.** Summarize, analyze and discuss your findings. Taking inspiration from research papers, try to give a clear overview of what you did and why. Don't be afraid of showing what did not work and try to understand also the reasons in that case.

Results can change a lot with the random seed. Run every comparison with **at least 3 seeds** and report the spread, not only the best run.

## What to submit

1. A folder with an `agent.py` and the files it needs. Start from [`exam/sample_submission/`](exam/sample_submission/agent.py). Name the folder with a nickname of your choice: it will appear on the public leaderboard.
2. Your training code, with the command that reproduces the submitted agent.
3. The report (follow the general guidelines for the projects that you can find on Moodle).

`agent.py` must define a class `Agent` with a method `act(obs)`. It receives the **raw** observation, so your normalisation statistics must be part of the submission. Loading the agent may take up to 60 s and each `act` call up to 2 s. Only the packages installed below are available.

Check your submission before you send it:

```bash
uv run --extra rl python exam/evaluate.py path/to/your_folder
uv run --extra rl python exam/evaluate.py path/to/your_folder --watch s_track --start 3
```

The first command prints your score on each public track, using the same rules and code as the final evaluation. If it works here, it will load for us too. The second shows one run in a window.

On Windows, use WSL: the scorer needs Linux or macOS.

## Grading

| Part | Weight |
|---|---|
| Implementation: correct, clear, reproducible | 40% |
| Report, with experiments and analysis | 50% |
| Hidden-track leaderboard | 10% |

As you can see, a well-analysed agent that finishes mid-table can get an excellent grade.

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this from the repository folder:

```bash
uv sync --extra rl
uv run --extra rl python exam/evaluate.py exam/sample_submission
```

Training runs on a laptop CPU: a few hundred thousand steps take minutes.

## Credits

The simulator comes from the [RLSS 2026 policy search tutorial](https://github.com/araffin/rlss26-pg-tutorial) by Antonin Raffin, released under the [MIT license](LICENSE). Look there if you want to get more familiar with the environments. Alternatively, you can give a look also at LAB7 (Policy Gradient), where we used the same environments.
