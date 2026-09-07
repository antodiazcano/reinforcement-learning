"""Script to test the PGM agent."""

import torch
from torch import nn

from src.agent_pgm.model import AgentPGM
from src.config import MLPArchitecture, config
from src.snake import SnakeAI

MODEL = AgentPGM()
GAME = SnakeAI(visualize=False)
N = 50


def test_create_mlp(model: AgentPGM) -> None:
    """Test for the creation of the MLP."""

    architecture: MLPArchitecture = [
        (64, 0.3, "leaky_relu"),
        (32, 0.0, "relu"),
    ]
    mlp = model._create_mlp(architecture)

    assert isinstance(mlp, nn.Sequential)
    assert isinstance(mlp[0], nn.Flatten)
    assert isinstance(mlp[1], nn.LazyLinear) and mlp[1].out_features == 64
    assert isinstance(mlp[2], nn.LeakyReLU)
    assert isinstance(mlp[3], nn.Dropout) and mlp[3].p == 0.3
    assert isinstance(mlp[4], nn.LazyLinear) and mlp[4].out_features == 32
    assert isinstance(mlp[5], nn.ReLU)
    assert isinstance(mlp[6], nn.LazyLinear)
    assert mlp[6].out_features == config.model.out_features


def test_forward() -> None:
    """Test for the forward pass."""

    for _ in range(N):
        output = MODEL(GAME)
        assert isinstance(output, torch.Tensor)
        assert output.shape == torch.Size([1, config.model.out_features])


def test_act() -> None:
    """Test for the act function."""

    for _ in range(N):
        action, log_prob = MODEL.act(GAME)
        assert MODEL.training
        assert isinstance(action, int)
        assert 0 <= action < config.model.out_features
        assert log_prob.shape == ()


def test_predict() -> None:
    """Test for the predict function."""

    for _ in range(N):
        action, probs = MODEL.predict(GAME)
        assert not MODEL.training
        assert isinstance(action, int)
        assert 0 <= action < config.model.out_features
        assert probs.shape == torch.Size([config.model.out_features])
        assert torch.all(probs > 0) and torch.all(probs < 1)
        assert torch.isclose(probs.sum(), torch.tensor(1.0))
