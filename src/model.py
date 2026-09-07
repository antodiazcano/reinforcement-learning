"""This script defines the model used for the PGM agent."""

import torch
from torch import nn
from torch.distributions import Categorical

from src.config import MLPArchitecture
from src.snake import SnakeAI


class AgentPGM(nn.Module):
    """Class to define PGM the agent."""

    def __init__(self, architecture: MLPArchitecture) -> None:
        """Constructor of the class.

        Args:
            architecture: Architecture of the MLP.
        """

        super().__init__()

        self.mlp = self._create_mlp(architecture)

    def _create_mlp(self, architecture: MLPArchitecture) -> nn.Sequential:
        """Creates the fully connected layers from the config architecture.

        Args:
            architecture: Architecture of the MLP. It is explained in `config.py`.

        Returns:
            Architecture of the fully connected layers.
        """

        activations = {"leaky_relu": nn.LeakyReLU(0.1), "relu": nn.ReLU()}
        layers: list[nn.Module] = [nn.Flatten()]

        for out_features, dropout, activation in architecture:
            layers.append(nn.LazyLinear(out_features))
            layers.append(activations[activation])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.LazyLinear(config.model.out_features))

        return nn.Sequential(*layers)

    def forward(self, game: SnakeAI) -> torch.Tensor:
        """Forward pass.

        Args:
            game: Instance representing the current game.

        Returns:
            Output of the network. Dimensions: [config.model.out_features].
        """

        game_tensor = game.game_to_tensor().unsqueeze(0).to(self.device)
        return self.mlp(game_tensor).squeeze(0)

    def act(self, game: SnakeAI) -> tuple[int, torch.Tensor]:
        """The agent actuates given the state. It is very important to return a tensor
        instead of a float in the log prob because otherwise the backward pass can not
        be done.

        Args:
            game: Current game.

        Returns:
            Action chosen and log probability of the action.
        """

        self.train()

        probs = torch.nn.functional.softmax(self(game))
        dist = Categorical(probs=probs)
        action = dist.sample()

        return action.item(), dist.log_prob(action)

    @torch.no_grad()
    def predict(self, game: SnakeAI, greedy: bool = True) -> tuple[int, torch.Tensor]:
        """The agent actuates given the state.

        Args:
            game: Current game.
            greedy: Whether to choose the action with the highest probability (`True`)
                or sample from the distribution (`False`).

        Returns:
            Action chosen and probabilities of the actions.
        """

        self.eval()

        probs = torch.nn.functional.softmax(self(game))
        action = (
            int(torch.argmax(probs))
            if greedy
            else Categorical(probs=probs).sample().item()
        )

        return action, probs
