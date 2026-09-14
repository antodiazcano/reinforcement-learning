"""Script to define the configuration used in the project."""

from dataclasses import dataclass, field
from typing import Literal

import torch

type Color = tuple[int, int, int]
type MLPArchitecture = list[tuple[int, float, Literal["leaky_relu", "relu"]]]


@dataclass
class PathsConfig:
    """Class to define the paths used."""

    image_path: str = "images/train_pgm.png"
    weights_path: str = "weights/agent_pgm.pt"


@dataclass
class GameConfig:
    """Class to define the game configuration."""

    # Colors
    red: Color = (200, 0, 0)
    white: Color = (255, 255, 255)
    black: Color = (0, 0, 0)

    # Game attributes
    block_size: int = 50
    width: int = 500
    height: int = 650
    initial_speed: int = 10
    max_score_training: int = 30


@dataclass
class RewardsConfig:
    """Class to define the rewards configuration."""

    top_reward: float = 10.0
    near_reward: float = 0.05
    far_reward: float = -0.05
    loss_reward: float = -10.0


@dataclass
class ModelConfig:
    """Class to define the model configuration. Each tuple represents (out_features,
    dropout_rate, activation). The last linear layer (to `out_features`, which is the
    number of possible decisions) is added automatically."""

    in_features: int = 5
    mlp_architecture: MLPArchitecture = field(
        default_factory=lambda: [
            (128, 0.1, "leaky_relu"),
            (64, 0.1, "leaky_relu"),
        ]
    )
    out_features: int = 3


@dataclass
class TrainConfig:
    """Class to define the training configuration."""

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 1_000
    gamma: float = 0.99
    lr: float = 1e-3
    patience: int = 200
    n_moving_average: int = 50
    delta: float = 1


@dataclass
class Config:
    """Class to define the overall configuration."""

    paths = PathsConfig()
    game = GameConfig()
    rewards = RewardsConfig()
    model = ModelConfig()
    training = TrainConfig()


config = Config()
