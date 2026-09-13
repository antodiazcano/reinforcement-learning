"""Script to test the Snake class."""

import pygame
import pytest
import torch

from src.config import config
from src.snake import Direction, SnakeAI


@pytest.fixture
def game() -> SnakeAI:
    """Dummy fixture."""

    return SnakeAI(visualize=False)


def test_place_food(game: SnakeAI) -> None:
    """Test for the _place_food function."""

    n = 10

    for _ in range(n):
        food = game._place_food()

        assert game.food is not None
        assert 0 <= food[0] < config.game.width
        assert 0 <= food[1] < config.game.height
        assert food[0] % config.game.block_size == 0
        assert food[1] % config.game.block_size == 0
        assert food not in game.snake


def test_move(game: SnakeAI) -> None:
    """Test for the _move function."""

    game = SnakeAI(visualize=False)
    initial_x, initial_y = game.snake[0]

    # Test move right
    new_x, new_y = game._move(Direction.RIGHT)
    assert new_x == initial_x + config.game.block_size
    assert new_y == initial_y

    # Test move left
    new_x, new_y = game._move(Direction.LEFT)
    assert new_x == initial_x - config.game.block_size
    assert new_y == initial_y

    # Test move up
    new_x, new_y = game._move(Direction.UP)
    assert new_x == initial_x
    assert new_y == initial_y - config.game.block_size

    # Test move down
    new_x, new_y = game._move(Direction.DOWN)
    assert new_x == initial_x
    assert new_y == initial_y + config.game.block_size


def test_is_collision(game: SnakeAI) -> None:
    """Tests for the is_collision function."""

    game.snake = [(0, 0), (config.game.block_size, 0), (2 * config.game.block_size, 0)]

    assert game._is_collision((-config.game.block_size, 0))  # out of bounds
    assert game._is_collision((config.game.block_size, 0))  # collision with itself
    assert not game._is_collision((0, config.game.block_size))  # no collision


def test_distance_to_food(game: SnakeAI) -> None:
    """Test for the _distance_to_food function."""

    game.snake[0] = (100, 100)
    game.food = (150, 120)
    expected_distance = abs(100 - 150) + abs(100 - 120)
    assert game._distance_to_food() == expected_distance


def test_play_step(game: SnakeAI) -> None:
    """Test for the play_step function with simple examples."""

    block = config.game.block_size

    # Moving closer to the food without eating it gives the positive reward
    head_x, head_y = game.snake[0]
    game.food = (head_x, head_y - 2 * block)
    game_over, reward = game.play_step(0)  # Move up
    assert not game_over
    assert game.snake[0] == (head_x, head_y - block)
    assert reward == config.rewards.positive_reward

    # Moving away from the food gives the negative reward
    game = SnakeAI(visualize=False)
    head_x, head_y = game.snake[0]
    game.food = (head_x, head_y - 2 * block)
    game_over, reward = game.play_step(1)  # Move down, away from the food
    assert not game_over
    assert game.snake[0] == (head_x, head_y + block)
    assert reward == config.rewards.negative_reward

    # Eating the food gives the top reward and increases the score
    game = SnakeAI(visualize=False)
    head_x, head_y = game.snake[0]
    game.food = (head_x, head_y - block)
    game_over, reward = game.play_step(0)  # Move up, onto the food
    assert not game_over
    assert game.score == 1
    assert reward == config.rewards.top_reward
    assert game.food != (head_x, head_y - block)

    # Colliding with the boundary ends the game
    game.snake = [(0, 0)]
    game_over, reward = game.play_step(2)  # Move left, out of bounds
    assert game_over
    assert reward == config.rewards.loss_reward


def test_play_step_times_out_without_food(game: SnakeAI) -> None:
    """An episode ends when the snake spends too long without eating."""

    game.steps_since_food = game.max_steps_since_food - 1
    game.food = (0, 0)

    assert game.play_step(0) == (True, config.rewards.loss_reward)


def test_play_step_handles_quit_event(
    game: SnakeAI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window-close event ends a visual game without moving the snake."""

    game.visualize = True
    monkeypatch.setattr(pygame.event, "get", lambda: [pygame.event.Event(pygame.QUIT)])

    assert game.play_step(0) == (True, 0)


@pytest.mark.parametrize(
    "action, expected_direction",
    [
        (0, Direction.UP),
        (1, Direction.DOWN),
        (2, Direction.LEFT),
        (3, Direction.RIGHT),
    ],
)
def test_get_direction(
    game: SnakeAI,
    action: int,
    expected_direction: Direction,
) -> None:
    """Test for the _get_direction function."""

    assert game._get_direction(action) == expected_direction


def test_get_direction_invalid_action(game: SnakeAI) -> None:
    """Test for the _get_direction function with an invalid action."""

    with pytest.raises(ValueError):
        game._get_direction(4)


def test_game_to_tensor(game: SnakeAI) -> None:
    """Test for the game_to_array function."""

    state_tensor = game.game_to_tensor()
    assert isinstance(state_tensor, torch.Tensor)
    assert (
        len(state_tensor.shape) == 1
        and state_tensor.shape[0] == config.model.in_features
    )


def test_game_to_tensor_example(game: SnakeAI) -> None:
    """Test for the game_to_array function with a simple hardcoded example."""

    block = config.game.block_size
    game.snake = [(0, block)]  # wall to the left, none of the rest around
    game.direction = Direction.UP
    game.food = (2 * block, 3 * block)  # down and to the right of the head

    state_tensor = game.game_to_tensor()
    expected_tensor = torch.tensor(
        # straight/right/left, direction l/r/u/d, food left/right/up/down
        [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1],
        dtype=torch.float32,
    )

    assert torch.equal(state_tensor, expected_tensor)
