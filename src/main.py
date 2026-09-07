"""Script to play the game with the trained agent."""

import torch

from src.agent_pgm.model import AgentPGM
from src.agent_pgm.train import PGMTrainer
from src.config import config
from src.snake import SnakeAI


def _train_agent() -> None:
    """Trains the PGM agent using the specified configuration."""

    agent = AgentPGM(config.model.mlp_architecture)
    trainer = PGMTrainer(agent)
    trainer.fit(epochs=config.train.epochs, gamma=config.train.gamma)


def main() -> None:
    """Plays a game with the trained PGM agent and saves a GIF of the gameplay."""

    agent = AgentPGM(config.model.mlp_architecture)
    agent.load_state_dict(torch.load(config.paths.weights_path))
    game = SnakeAI()

    game_over = False
    while not game_over:
        action, _ = agent.predict(game, greedy=True)
        game_over, _ = game.play_step(action)

    print(f"Score: {game.score}")


if __name__ == "__main__":
    main()
