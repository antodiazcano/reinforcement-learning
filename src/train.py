"""Script for the training of the PGM agent."""

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from src.config import config
from src.early_stopping import EarlyStopping
from src.loss import PGMLoss
from src.model import AgentPGM
from src.snake import SnakeAI


class PGMTrainer:
    """Class to train the PGM agent."""

    def __init__(self, agent: AgentPGM) -> None:
        """Constructor of the class.

        Args:
            agent: Model of the agent.
        """

        self.agent = agent
        self.optim = torch.optim.Adam(self.agent.parameters(), config.training.lr)
        self.rewards: list[float] = []
        self.criterion = PGMLoss(config.training.gamma)
        self.early_stopping = EarlyStopping(
            config.training.patience,
            config.training.n_moving_average,
            config.training.delta,
        )

    def _simulate_one_episode(self) -> tuple[list[int], list[torch.Tensor]]:
        """Simulates one game.

        Returns:
            Rewards and log probs obtained in each step.
        """

        log_probs: list[torch.Tensor] = []
        rewards: list[int] = []
        game = SnakeAI(visualize=False)

        game_over = False
        while not game_over:
            action, log_prob = self.agent.act(game)
            game_over, reward = game.play_step(action)
            rewards.append(reward)
            log_probs.append(log_prob)

        return rewards, log_probs

    def fit(
        self,
        epochs: int,
        *,
        image_path: str = config.paths.image_path,
        weights_path: str = config.paths.weights_path,
    ) -> None:
        """Training of the agent.

        Args:
            epochs: Number of epochs to train.
            image_path: Path so save the evolution of the training.
            weights_path: Path to save the weights of the agent.
        """

        print_every = max(10, epochs // 10)

        for epoch in tqdm(range(1, epochs + 1)):
            # Simulate one episode
            rewards, log_probs = self._simulate_one_episode()
            self.rewards.append(sum(rewards) / len(rewards))
            # Early stopping
            self.early_stopping(self.rewards, self.agent.state_dict(), weights_path)
            if self.early_stopping.apply_early_stop:
                print("Early stopping...")
                break
            # Compute loss and optimize policy
            policy_loss = self.criterion(rewards, log_probs)
            self.optim.zero_grad()
            policy_loss.backward()
            self.optim.step()
            # Verbose
            if epoch % print_every == 0 or epoch == 1 or epoch == epochs:
                print(f"Episode {epoch} / {epochs}\tScore: {self.rewards[-1]:.3f}")

        self.plot_training(image_path)

    def plot_training(self, path: str) -> None:
        """Saves the plot of the rewards obtained during the training.

        Args:
            path: Path to save the evolution of the training.
        """

        fig, axs = plt.subplots(1, 1, figsize=(16, 6))

        axs.grid()
        axs.set_xlabel("Epoch")
        axs.set_ylabel("Mean Reward")
        axs.plot(range(1, len(self.rewards) + 1), self.rewards)

        fig.savefig(path)
        plt.close(fig)
