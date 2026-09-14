"""Script to test the Pong game."""

import pygame
import pytest
import torch

from src.config import config
from src.pong import PongGame


@pytest.fixture
def game() -> PongGame:
    """Creates a headless game."""

    return PongGame(visualize=False)


def test_actions(game: PongGame) -> None:
    """The three actions move left, stay, and right."""

    initial_x = game.paddle_x
    game.play_step(0)
    assert game.paddle_x == initial_x - config.game.block_size
    game.play_step(1)
    assert game.paddle_x == initial_x - config.game.block_size
    game.play_step(2)
    assert game.paddle_x == initial_x

    with pytest.raises(ValueError):
        game.play_step(3)


@pytest.mark.parametrize("caught", [True, False])
def test_play_step(game: PongGame, caught: bool) -> None:
    """A catch bounces the ball and a miss ends the game."""

    bottom = config.game.height - config.game.block_size
    game.ball_position.update(game.paddle_x if caught else 0, bottom - 40)
    game.ball_velocity.update(20, 40)

    game_over, reward = game.play_step(1)

    assert game_over is not caught
    assert game.score == int(caught)
    expected = config.rewards.top_reward if caught else config.rewards.loss_reward
    assert reward == expected
    if caught:
        assert game.ball_position.y == bottom
        assert game.ball_velocity == pygame.Vector2(20, -40)


def test_wall_bounces(game: PongGame) -> None:
    """Walls reflect the ball without changing its speed."""

    game.ball_position.update(10, 10)
    game.ball_velocity.update(-20, -20)

    game.play_step(1)

    assert game.ball_position == pygame.Vector2(0, 0)
    assert game.ball_velocity == pygame.Vector2(20, 20)


def test_distance_rewards(game: PongGame) -> None:
    """The paddle is rewarded for moving horizontally closer to the ball."""

    game.ball_position.update(0, 100)
    game.ball_velocity.update(0, 0)
    assert game.play_step(0) == (False, config.rewards.near_reward)

    game.paddle_x = (config.game.width - game.paddle_width) // 2
    game.ball_velocity.x = 2 * config.game.block_size
    assert game.play_step(2) == (False, config.rewards.far_reward)


def test_game_to_tensor(game: PongGame) -> None:
    """The state contains normalized positions and velocity."""

    state = game.game_to_tensor()

    assert state.shape == torch.Size([5])
    assert torch.all(state >= -1) and torch.all(state <= 1)


def test_quit_event(game: PongGame, monkeypatch: pytest.MonkeyPatch) -> None:
    """A window-close event ends a visual game."""

    game.visualize = True
    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [pygame.event.Event(pygame.QUIT)],  # pylint: disable=E1101
    )

    assert game.play_step(1) == (True, 0)
