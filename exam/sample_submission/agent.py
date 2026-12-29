"""Sample submission: a hand-tuned PD controller. Replace it with your trained agent."""

import numpy as np


class Agent:
    def __init__(self) -> None:
        # Load your model and normalisation statistics here, e.g.
        #   self.policy = torch.load("policy.pt")
        # Paths are relative to this folder.
        self.kp, self.kd, self.k_heading, self.speed = 0.01, 0.004, 0.5, 0.5

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Map the raw (not normalised) 12-D observation to [left, right] wheel commands in [-1, 1]."""
        steering = self.kp * obs[0] + self.kd * obs[2] + self.k_heading * obs[1]
        return np.array([self.speed + steering, self.speed - steering], dtype=np.float32)

    def reset(self) -> None:
        """Optional. Called before every run: clear any memory your agent keeps between steps."""
