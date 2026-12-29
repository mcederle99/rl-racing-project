"""Runs one student agent in its own process. Started by pg_tutorial.submission, not by hand.

Reads 12 float32 observations on stdin, writes 2 float32 actions on stdout.
"""

import importlib.util
import os
import sys

import numpy as np

OBS_DIM, ACTION_DIM = 12, 2


def main() -> None:
    # Keep the pipes for ourselves: anything the agent prints goes to stderr (the log file).
    inp, out = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)

    sys.path[0] = os.getcwd()  # the submission folder, so agent.py can import its own modules
    spec = importlib.util.spec_from_file_location("agent", "agent.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent"] = module
    spec.loader.exec_module(module)
    agent = module.Agent()
    out.write(b"K")
    out.flush()

    while command := inp.read(1):
        if command == b"R":
            if hasattr(agent, "reset"):
                agent.reset()
            out.write(b"K")
        else:
            obs = np.frombuffer(inp.read(4 * OBS_DIM), dtype=np.float32).copy()
            action = np.asarray(agent.act(obs), dtype=np.float32)
            if action.shape != (ACTION_DIM,):
                raise ValueError(f"act() must return an array of shape (2,), got {action.shape}")
            if not np.isfinite(action).all():
                raise ValueError(f"act() returned a non-finite action: {action}")
            out.write(action.tobytes())
        out.flush()


if __name__ == "__main__":
    main()
