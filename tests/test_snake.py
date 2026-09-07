"""Script to test the Snake class."""

import pytest
import torch

from src.config import config
from src.snake import Direction, SnakeAI

# Arreglar test_get_direction y poner ejemplos sencillos hardcodeados en play_step y game_to_tensor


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
    """Test for the play_step function."""

    # Move is ok
    initial_position = game.snake[0]
    game.play_step(0)  # Move straight
    assert game.snake[0] != initial_position

    # Eating food is ok
    before_food = (game.snake[0][0] + config.game.block_size, game.snake[0][1])
    game.food = before_food
    game.play_step(0)
    assert game.score == 1 and game.food != before_food


@pytest.mark.parametrize(
    "current_direction, action, expected_direction",
    [
        (Direction.RIGHT, 0, Direction.RIGHT),
        (Direction.RIGHT, 1, Direction.DOWN),
        (Direction.RIGHT, 2, Direction.UP),
        (Direction.UP, 0, Direction.UP),
        (Direction.UP, 1, Direction.RIGHT),
        (Direction.UP, 2, Direction.LEFT),
        (Direction.LEFT, 0, Direction.LEFT),
        (Direction.LEFT, 1, Direction.UP),
        (Direction.LEFT, 2, Direction.DOWN),
        (Direction.DOWN, 0, Direction.DOWN),
        (Direction.DOWN, 1, Direction.LEFT),
        (Direction.DOWN, 2, Direction.RIGHT),
    ],
)
def test_get_direction(
    game: SnakeAI,
    current_direction: Direction,
    action: int,
    expected_direction: Direction,
) -> None:
    """Test for the _get_direction function."""

    game.direction = current_direction
    assert game._get_direction(action) == expected_direction


def test_game_to_tensor(game: SnakeAI) -> None:
    """Test for the game_to_array function."""

    state_tensor = game.game_to_tensor()
    assert isinstance(state_tensor, torch.Tensor)
    assert (
        len(state_tensor.shape) == 1
        and state_tensor.shape[0] == config.model.out_features
    )
