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
    log_probs = [np.log(np.random.uniform(0, 1)) for _ in range(steps)]

    loss = loss_fn(rewards, log_probs)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == torch.Size([])


def test_hardcode_example() -> None:
    """Test for a hardcoded example of the PGMLoss."""

    loss_fn = PGMLoss()
    rewards = [0, 1, 0, 1]
    log_probs = [np.log(0.5) for _ in rewards]

    loss = loss_fn(rewards, log_probs)
    expected_loss = torch.tensor(1)

    assert isinstance(loss, torch.Tensor)
    assert loss.shape == torch.Size([])
    assert torch.isclose(loss, expected_loss)
