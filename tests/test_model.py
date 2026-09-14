"""Script to test the PGM agent."""

import torch
from torch import nn

from src.config import MLPArchitecture, config
from src.model import AgentPGM
from src.pong import PongGame

ARCHITECTURE: MLPArchitecture = [
    (64, 0.3, "leaky_relu"),
    (32, 0.0, "relu"),
]
MODEL = AgentPGM(ARCHITECTURE)
GAME = PongGame(visualize=False)
N = 50


def test_create_mlp() -> None:
    """Test for the creation of the MLP."""

    mlp = MODEL._create_mlp(ARCHITECTURE)

    assert isinstance(mlp, nn.Sequential)
    assert isinstance(mlp[0], nn.Linear) and mlp[0].out_features == 64
    assert isinstance(mlp[1], nn.LeakyReLU)
    assert isinstance(mlp[2], nn.Dropout) and mlp[2].p == 0.3
    assert isinstance(mlp[3], nn.Linear) and mlp[3].out_features == 32
    assert isinstance(mlp[4], nn.ReLU)
    assert isinstance(mlp[5], nn.Linear)
    assert mlp[5].out_features == config.model.out_features


def test_forward() -> None:
    """Test for the forward pass."""

    for _ in range(N):
        output = MODEL(GAME)
        assert isinstance(output, torch.Tensor)
        assert output.shape == torch.Size([config.model.out_features])


def test_forward_uses_model_dtype() -> None:
    """The game state follows the model's dtype."""

    model = AgentPGM(ARCHITECTURE).double()

    assert model(GAME).dtype == torch.float64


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
