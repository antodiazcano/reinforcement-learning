"""Script to represent the game."""

import random

import pygame
import torch

from src.config import Direction, config


class SnakeAI:
    """Class to represent the Snake game for AI playing."""

    def __init__(self, visualize: bool = True) -> None:
        """Constructor of the class.

        Args:
            visualize: `True` if we want to show the game on screen, `False` otherwise.
        """

        # Start pygame
        self.visualize = visualize
        if self.visualize:
            pygame.init()  # pylint: disable=E1101
            self.display = pygame.display.set_mode(
                (config.game.width, config.game.height)
            )
            pygame.display.set_caption("Snake")
            self.font = pygame.font.SysFont(
                config.game.font_name, config.game.font_size
            )
        self.clock = pygame.time.Clock()

        # Snake attributes. The snake is represented as a list of pixels, initially 3.
        # The head will always be the first element. At first it's in the center.
        head_x = config.game.width // 2
        head_y = config.game.height // 2
        self.snake = [
            (head_x, head_y),
            (head_x - config.game.block_size, head_y),
            (head_x - 2 * config.game.block_size, head_y),
        ]

        # Other attributes
        self.direction = Direction.UP
        self.speed = config.game.initial_speed
        self.score = 0
        self.steps_since_food = 0
        self.max_steps_since_food = 100
        self.food = self._place_food()

    def _place_food(self) -> tuple[int, int]:
        """Places the food in a random cell.

        Returns:
            New position of the food.
        """

        random_x = random.randrange(0, config.game.width, config.game.block_size)
        random_y = random.randrange(0, config.game.height, config.game.block_size)
        while (random_x, random_y) in self.snake:
            random_x = random.randrange(0, config.game.width, config.game.block_size)
            random_y = random.randrange(0, config.game.height, config.game.block_size)

        return random_x, random_y

    def _move(self, direction: Direction) -> tuple[int, int]:
        """Updates the position of the head of the snake.

        Args:
            direction: Direction where the move has been made.

        Returns:
            New coordinates of the head.
        """

        head_x = self.snake[0][0]
        head_y = self.snake[0][1]

        match direction:
            case Direction.RIGHT:
                head_x += config.game.block_size
            case Direction.LEFT:
                head_x -= config.game.block_size
            case Direction.DOWN:
                head_y += config.game.block_size
            case Direction.UP:
                head_y -= config.game.block_size

        return head_x, head_y

    def _is_collision(self, point: tuple[int, int]) -> bool:
        """Checks if a point collides with the boundary or with snake.

        Args:
            point: Point to check.

        Returns:
            Boolean variable indicating if there is collision or not.
        """

        point_x, point_y = point[0], point[1]

        # Hits boundary
        # Would not it be point_y < config.game.block_size?
        hits_horizontal_boundary = (
            point_y < 0 or point_y > config.game.height - config.game.block_size
        )
        hits_vertical_boundary = (
            point_x < 0 or point_x > config.game.width - config.game.block_size
        )
        if hits_horizontal_boundary or hits_vertical_boundary:
            return True

        # Hits itself (if the condition is `False`, it means no collision)
        return (point_x, point_y) in self.snake[1:]

    def _distance_to_food(self) -> int:
        """Obtains the L1 distance from the head of the snake to the food.

        Returns:
            L1 distance from the head of the snake to the food.
        """

        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        return abs(head_x - food_x) + abs(head_y - food_y)

    def play_step(self, action: int) -> tuple[bool, int]:
        """Moves the snake depending on the action chosen.

        Args:
            action: Action predicted by the agent.

        Returns:
            Boolean variable indicating if the game is over and the reward obtained.
        """

        if self.visualize and any(
            event.type == pygame.QUIT  # pylint: disable=E1101
            for event in pygame.event.get()
        ):
            return True, 0

        # Move
        self.steps_since_food += 1
        prev_distance_to_food = self._distance_to_food()
        self.direction = self._get_direction(action)
        new_head = self._move(self.direction)
        self.snake.insert(0, new_head)
        new_distance_to_food = self._distance_to_food()

        # Update UI and clock
        if self.visualize:
            self._update_ui()
            self.clock.tick(self.speed)

        # Check collision
        if self._is_collision(self.snake[0]):
            return True, config.rewards.loss_reward

        # Check if we eat food
        if self.snake[0] == self.food:
            self.score += 1
            self.steps_since_food = 0
            self.food = self._place_food()
            self.speed += config.game.increment_speed
            return False, config.rewards.top_reward

        # Delete last element (only if the snake has not eaten food)
        self.snake.pop()

        if self.steps_since_food >= self.max_steps_since_food:
            return True, config.rewards.loss_reward

        if new_distance_to_food < prev_distance_to_food:
            return False, config.rewards.positive_reward

        return False, config.rewards.negative_reward

    def _get_direction(self, action: int) -> Direction:
        """Updates the direction of the snake.

        Args:
            action: Number representing the change of direction.

        Returns:
            New direction of the snake.

        Raises:
            ValueError: If the action is not valid.
        """

        match action:
            case 0:
                return Direction.UP
            case 1:
                return Direction.DOWN
            case 2:
                return Direction.LEFT
            case 3:
                return Direction.RIGHT
            case _:
                raise ValueError("Invalid action!")

    def _update_ui(self) -> None:
        """Updates the user interface (only if `visualize` is `True`)."""

        self.display.fill(config.game.black)

        # Draw snake
        for point in self.snake:
            pygame.draw.rect(
                self.display,
                config.game.light_blue,
                pygame.Rect(
                    point[0], point[1], config.game.block_size, config.game.block_size
                ),
            )
            pygame.draw.rect(
                self.display,
                config.game.dark_blue,
                pygame.Rect(
                    point[0] + config.game.block_size // 5,
                    point[1] + config.game.block_size // 5,
                    config.game.block_size // 2,
                    config.game.block_size // 2,
                ),
            )

        # Draw food
        pygame.draw.rect(
            self.display,
            config.game.red,
            pygame.Rect(
                self.food[0],
                self.food[1],
                config.game.block_size,
                config.game.block_size,
            ),
        )

        # Draw score
        text = self.font.render(f"Score: {self.score}", True, config.game.white)
        self.display.blit(text, [0, 0])

        # Display
        pygame.display.flip()

    def game_to_tensor(self) -> torch.Tensor:
        """Obtains a tensor that represents the current game.

        Returns:
            Tensor representing the current game. Dimensions: [11].
        """

        # Head and points around head
        head_x, head_y = self.snake[0]
        point_l = (head_x - config.game.block_size, head_y)
        point_r = (head_x + config.game.block_size, head_y)
        point_u = (head_x, head_y - config.game.block_size)
        point_d = (head_x, head_y + config.game.block_size)

        # Current direction as one hot
        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        # Possible collisions
        collision_straight = (
            (dir_r and self._is_collision(point_r))
            or (dir_l and self._is_collision(point_l))
            or (dir_u and self._is_collision(point_u))
            or (dir_d and self._is_collision(point_d))
        )
        collision_right = (
            (dir_u and self._is_collision(point_r))
            or (dir_d and self._is_collision(point_l))
            or (dir_l and self._is_collision(point_u))
            or (dir_r and self._is_collision(point_d))
        )
        collision_left = (
            (dir_d and self._is_collision(point_r))
            or (dir_u and self._is_collision(point_l))
            or (dir_r and self._is_collision(point_u))
            or (dir_l and self._is_collision(point_d))
        )

        # Final representation
        return torch.tensor(
            [
                # Possible collisions
                collision_straight,
                collision_right,
                collision_left,
                # Current direction
                dir_l,
                dir_r,
                dir_u,
                dir_d,
                # Food location
                self.food[0] < self.snake[0][0],  # food left
                self.food[0] > self.snake[0][0],  # food right
                self.food[1] < self.snake[0][1],  # food up
                self.food[1] > self.snake[0][1],  # food down
            ],
            dtype=torch.float32,
        )
