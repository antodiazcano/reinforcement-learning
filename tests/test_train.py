"""Test for the train of the PGM agent."""

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from src.config import MLPArchitecture, config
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


@pytest.fixture
def weights_path() -> Iterator[Path]:
    """Creates a weights folder and removes it after the test."""

    with TemporaryDirectory() as directory:
        yield Path(directory) / "agent_pgm_test.pt"


def test_simulate_episode(trainer: PGMTrainer) -> None:
    """Test for the _simulate_one_episode function."""

    rewards, log_probs = trainer._simulate_one_episode()

    assert isinstance(rewards, list) and isinstance(rewards[0], float)
    assert isinstance(log_probs, list) and isinstance(log_probs[0], torch.Tensor)
    assert len(rewards) == len(log_probs)


def test_fit(trainer: PGMTrainer, tmp_path: Path, weights_path: Path) -> None:
    """Test for the fit function."""

    image_path = tmp_path / "images" / "train_pgm_test.png"
    moving_average_path = image_path.with_stem(f"{image_path.stem}_moving_average")
    image_path.parent.mkdir()
    epochs = config.training.n_moving_average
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
    assert trainer.early_stopping.best_reward != -float("inf")
    saved_params = torch.load(weights_path, weights_only=True)
    assert saved_params.keys() == new_params.keys()
    assert image_path.exists()
    assert moving_average_path.exists()
    assert weights_path.exists()
