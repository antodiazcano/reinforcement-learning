"""Script to define the configuration used in the project."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch


class Direction(Enum):
    """Class to define the possible directions we can choose."""

    UP = 0
    DOWN = 1
    RIGHT = 2
    LEFT = 3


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
    white: Color = (255, 255, 255)
    red: Color = (200, 0, 0)
    light_blue: Color = (0, 0, 255)
    dark_blue: Color = (0, 100, 255)
    black: Color = (0, 0, 0)

    # Style
    font_name: str = "arial"
    font_size: int = 25

    # Game attributes
    block_size: int = 20
    width: int = 640
    height: int = 480
    initial_speed: int = 10
    increment_speed: int = 1


@dataclass
class RewardsConfig:
    """Class to define the rewards configuration."""

    top_reward: int = 10
    positive_reward: int = 1
    loss_reward: int = -10
    negative_reward: int = -1


@dataclass
class ModelConfig:
    """Class to define the model configuration. Each tuple represents (out_features,
    dropout_rate, activation). The last linear layer (to `out_features`, which is the
    number of possible decisions) is added automatically."""

    in_features: int = 11
    mlp_architecture: MLPArchitecture = field(
        default_factory=lambda: [
            (128, 0.3, "leaky_relu"),
            (64, 0.3, "leaky_relu"),
        ]
    )
    out_features: int = 4


@dataclass
class TrainConfig:
    """Class to define the training configuration."""

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 1_000
    gamma: float = 0.9
    lr: float = 1e-3
    patience: int = 25
    n_moving_average: int = 10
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
