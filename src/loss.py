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
        n_steps = len(rewards)
        discounted_returns = [0.0] * n_steps
        for current_step in range(n_steps - 1, -1, -1):
            g = 0.0
            for future_step in range(current_step + 1, n_steps):
                discount = self.gamma ** (future_step - current_step - 1)
                g += discount * rewards[future_step]
            discounted_returns[current_step] = g

        # Calculate loss function
        loss = torch.tensor(0.0, device=log_probs[0].device)
        for t in range(n_steps):
            loss += discounted_returns[t] * log_probs[t]

        return -loss / n_steps
