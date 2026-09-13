"""Script to test early stopping."""

from pathlib import Path

import pytest
import torch

from src.early_stopping import EarlyStopping

STATE_DICT = {"weight": torch.tensor(1.0)}


@pytest.fixture
def early_stopping() -> EarlyStopping:
    """Dummy fixture."""

    return EarlyStopping(patience=3, n_moving_average=1, delta=0.0)


@pytest.fixture
def weights_path(tmp_path: Path) -> str:
    """Path whose parent exists, as required by the save API."""

    path = tmp_path / "weights" / "early_stopping_test.pt"
    path.parent.mkdir()
    return str(path)


def test_apply_early_stop(early_stopping: EarlyStopping, weights_path: str) -> None:
    """Test for the apply_early_stop property."""

    early_stopping([1.0], STATE_DICT, weights_path)  # sets the best reward to 1.0

    for _ in range(early_stopping.patience):
        assert not early_stopping.apply_early_stop
        early_stopping([0.0], STATE_DICT, weights_path)  # does not improve

    assert early_stopping.apply_early_stop


def test_call_improves(early_stopping: EarlyStopping, weights_path: str) -> None:
    """Test for the __call__ function when the reward improves."""

    early_stopping([1.0], STATE_DICT, weights_path)

    assert early_stopping.best_reward == 1.0
    assert early_stopping.epochs_without_improvement == 0
    assert Path(weights_path).exists()


def test_call_does_not_improve(
    early_stopping: EarlyStopping, weights_path: str
) -> None:
    """Test for the __call__ function when the reward does not improve."""

    early_stopping([1.0], STATE_DICT, weights_path)
    early_stopping([0.0], STATE_DICT, weights_path)

    assert early_stopping.best_reward == 1.0
    assert early_stopping.epochs_without_improvement == 1


def test_call_moving_average(weights_path: str) -> None:
    """Test for the moving average of the rewards used in __call__."""

    early_stopping = EarlyStopping(patience=3, n_moving_average=2, delta=0.0)
    early_stopping([0.0, 2.0, 4.0], STATE_DICT, weights_path)

    assert early_stopping.best_reward == 3.0


def test_reset(early_stopping: EarlyStopping, weights_path: str) -> None:
    """Test for the reset function."""

    early_stopping([1.0], STATE_DICT, weights_path)
    early_stopping.reset()

    assert early_stopping.epochs_without_improvement == 0
    assert early_stopping.best_reward == -float("inf")
