"""Test for the train of the PGM agent."""

import os

import torch

from src.agent_pgm.model import AgentPGM
from src.agent_pgm.train import PGMTrainer

TRAINER = PGMTrainer(AgentPGM())


def test_simulate_episode() -> None:
    """Test for the _simulate_one_episode function."""

    rewards, log_probs = TRAINER._simulate_one_episode()

    assert isinstance(rewards, list) and isinstance(rewards[0], int)
    assert isinstance(log_probs, list) and isinstance(log_probs[0], torch.Tensor)


def test_fit() -> None:
    """Test for the fit function."""

    image_path = "images/tests/train_pgm_test.png"
    weights_path = "weights/tests/agent_pgm_test.pt"
    epochs = 2
    prev_params = TRAINER.agent.state_dict()
    TRAINER.fit(
        epochs,
        image_path=image_path,
        weights_path=weights_path,
    )
    new_params = TRAINER.agent.state_dict()

    assert prev_params != new_params
    assert os.path.exists(image_path) and os.path.exists(weights_path)
