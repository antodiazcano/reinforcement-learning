"""Script to test the loss function."""

import numpy as np
import torch

from src.config import config
from src.loss import PGMLoss


def test_forward() -> None:
    """Test for the forward pass of the PGMLoss."""

    loss_fn = PGMLoss()

    steps = 10
    rewards = [np.random.randint(0, config.model.out_features) for _ in range(steps)]
    log_probs = [torch.log(torch.rand(())) for _ in range(steps)]

    loss = loss_fn(rewards, log_probs)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == torch.Size([])


def test_hardcode_example() -> None:
    """Test for a hardcoded example of the PGMLoss."""

    loss_fn = PGMLoss(gamma=0.5)
    rewards = [0, 1, 0, 1]
    log_probs = [torch.log(torch.tensor(0.5)) for _ in rewards]

    loss = loss_fn(rewards, log_probs)
    # Algorithm 1: each action uses rewards from the following timestep onward.
    expected_returns = torch.tensor([1.25, 0.5, 1.0, 0.0])
    expected_loss = -torch.log(torch.tensor(0.5)) * expected_returns.mean()

    assert isinstance(loss, torch.Tensor)
    assert loss.shape == torch.Size([])
    assert torch.isclose(loss, expected_loss)
