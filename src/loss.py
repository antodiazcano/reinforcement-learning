"""Script to define the loss function."""

import torch
from torch import nn


class PGMLoss(nn.Module):
    """Class to define the loss function for the PGM agent."""

    def __init__(self, gamma: float = 0.9) -> None:
        """Constructor of the class.

        Args:
            gamma: Discount factor for future rewards.
        """

        super().__init__()

        self.gamma = gamma

    def forward(
        self, rewards: list[int], log_probs: list[torch.Tensor]
    ) -> torch.Tensor:
        """Computes the loss for the agent.

        Args:
            rewards: Reward obtained in each step.
            log_probs: Log probability of each step.

        Returns:
            The computed loss.
        """

        # Compute discounted returns
        discounted_returns: list[float] = []
        n_steps = len(rewards)
        for t in range(n_steps, 0, -1):
            g = 0.0
            for k in range(t, n_steps):
                g += self.gamma ** (k - t) * rewards[k]
            discounted_returns.insert(0, g)

        # Calculate loss function
        policy_loss = torch.tensor(0.0)
        for prob, disc_return in zip(log_probs, discounted_returns):
            policy_loss += -prob * disc_return

        return policy_loss / len(log_probs)
