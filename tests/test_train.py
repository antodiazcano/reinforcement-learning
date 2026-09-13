"""Test for the train of the PGM agent."""

from pathlib import Path

import pytest
import torch

from src.config import MLPArchitecture
from src.model import AgentPGM
from src.train import PGMTrainer

ARCHITECTURE: MLPArchitecture = [
    (64, 0.3, "leaky_relu"),
    (32, 0.0, "relu"),
]


@pytest.fixture
def trainer() -> PGMTrainer:
    """Create an independent trainer for each test."""

    return PGMTrainer(AgentPGM(ARCHITECTURE))


def test_simulate_episode(trainer: PGMTrainer) -> None:
    """Test for the _simulate_one_episode function."""

    rewards, log_probs = trainer._simulate_one_episode()

    assert isinstance(rewards, list) and isinstance(rewards[0], int)
    assert isinstance(log_probs, list) and isinstance(log_probs[0], torch.Tensor)


def test_fit(trainer: PGMTrainer, tmp_path: Path) -> None:
    """Test for the fit function."""

    image_path = tmp_path / "images" / "train_pgm_test.png"
    weights_path = tmp_path / "weights" / "agent_pgm_test.pt"
    image_path.parent.mkdir()
    weights_path.parent.mkdir()
    epochs = 2
    prev_params = {
        name: value.clone() for name, value in trainer.agent.state_dict().items()
    }
    trainer.fit(
        epochs,
        image_path=str(image_path),
        weights_path=str(weights_path),
    )
    new_params = trainer.agent.state_dict()

    assert any(
        not torch.equal(prev_params[name], value) for name, value in new_params.items()
    )
    assert image_path.exists() and weights_path.exists()
