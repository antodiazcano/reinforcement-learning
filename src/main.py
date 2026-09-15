"""Script to play the game with the trained agent."""

import pygame
import torch

from src.config import config
from src.model import AgentPGM
from src.pong import PongGame
from src.train import PGMTrainer


def main() -> None:
    """Trains the PGM agent and plays one Pong game."""

    agent = AgentPGM(config.model.mlp_architecture).to(config.training.device)

    train = False
    if train:
        trainer = PGMTrainer(agent)
        trainer.fit(epochs=config.training.epochs)

    agent.load_state_dict(
        torch.load(
            config.paths.weights_path,
            map_location=config.training.device,
            weights_only=True,
        )
    )

    game = PongGame()
    game_over = False
    while (not game_over) and (game.score < config.game.max_score_training):
        action, _ = agent.predict(game, greedy=True)
        game_over, _ = game.play_step(action)
    pygame.quit()  # pylint: disable=E1101

    print(f"Score: {game.score}")


if __name__ == "__main__":
    main()
