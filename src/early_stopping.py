"""Script to define early stopping."""

import numpy as np
import torch


class EarlyStopping:
    """Class to implement early stopping during training."""

    def __init__(
        self, patience: int, n_moving_average: int = 10, delta: float = 5e-3
    ) -> None:
        """Constructor of the class.

        Args:
            patience: Epochs allowed without improving validation loss until the
                training is stopped.
            n_moving_average: Number of episodes to consider for the moving average of
                the reward.
            delta: Minimum change in the validation loss to consider an improvement.
        """

        self.patience = patience
        self.n_moving_average = n_moving_average
        self.delta = delta
        self.epochs_without_improvement = 0
        self.best_reward = -np.inf

    @property
    def apply_early_stop(self) -> bool:
        """Flag to decide if early stopping should be applied or not.

        Returns:
            `True` if early stopping should be applied, `False` otherwise.
        """

        return self.epochs_without_improvement >= self.patience

    def __call__(
        self, rewards: list[float], model_state_dict: dict[str, torch.Tensor], path: str
    ) -> None:
        """Call method.

        Args:
            rewards: List with the rewards obtained.
            model_state_dict: State dict of the model.
            path: Path where the parameters of the model are saved if the new reward
                is the best one obtained.
        """

        if len(rewards) < self.n_moving_average:
            return

        moving_avg_reward = np.mean(rewards[-self.n_moving_average :])

        if moving_avg_reward <= self.best_reward + self.delta:  # we do not improve
            self.epochs_without_improvement += 1
        else:  # we improve
            self.best_reward = moving_avg_reward
            self.epochs_without_improvement = 0
            self.save_parameters(model_state_dict, path)

    def save_parameters(
        self, model_state_dict: dict[str, torch.Tensor], path: str
    ) -> None:
        """Saves the parameters of the model.

        Args:
            model_state_dict: State dict of the model.
            path: Path where the parameters of the model are saved.
        """

        torch.save(model_state_dict, path)

    def reset(self) -> None:
        """Resets the early stopping status."""

        self.epochs_without_improvement = 0
        self.best_reward = -np.inf
