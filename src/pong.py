"""Script to represent the Pong game."""

import random

import pygame
import torch

from src.config import config


class PongGame:
    """Class to represent the Pong game."""

    def __init__(self, visualize: bool = True) -> None:
        """Creates a paddle and an object at the top of the screen.

        Args:
            visualize: `True` to visualize the game, `False` otherwise.
        """

        self.visualize = visualize
        if self.visualize:
            pygame.init()  # pylint: disable=E1101
            self.display = pygame.display.set_mode(
                (config.game.width, config.game.height)
            )
            pygame.display.set_caption("Pong")
            self.clock = pygame.time.Clock()

        self.score = 0

        self.paddle_width = 3 * config.game.block_size
        self.paddle_x = (config.game.width - self.paddle_width) // 2

        self.ball_position = pygame.Vector2(
            random.uniform(0, config.game.width - config.game.block_size), 0
        )
        self.ball_velocity = pygame.Vector2(config.game.block_size, 0).rotate(
            random.uniform(45, 135)
        )

    def _move_paddle(self, action: int) -> None:
        """Moves the paddle left, nowhere, or right.

        Args:
            action: Action to perform.
        """

        match action:
            case 0:
                self.paddle_x -= config.game.block_size
            case 1:
                pass
            case 2:
                self.paddle_x += config.game.block_size
            case _:
                raise ValueError("Invalid action!")

        self.paddle_x = min(
            max(0, self.paddle_x), config.game.width - self.paddle_width
        )

    def _distance_to_ball(self) -> float:
        """Computes the horizontal distance of the paddle to the ball.

        Returns:
            Euclidean distance of the paddle to the ball.
        """

        paddle_center = self.paddle_x + self.paddle_width / 2
        ball_center = self.ball_position.x + config.game.block_size / 2

        return abs(paddle_center - ball_center)

    def play_step(self, action: int) -> tuple[bool, float]:
        """Moves the game one step and returns whether it ended and its reward.

        Args:
            action: Action to perform.

        Returns:
            - `True` if the game is over, `False` otherwise.
            - Reward obtained after the action.
        """

        if self.visualize and any(
            event.type == pygame.QUIT  # pylint: disable=E1101
            for event in pygame.event.get()
        ):
            return True, 0.0

        # Update ball
        self.ball_position += self.ball_velocity

        # The ball collides with the right or left wall
        right_wall = config.game.width - config.game.block_size
        if self.ball_position.x <= 0 or self.ball_position.x >= right_wall:
            self.ball_position.x = min(max(0, self.ball_position.x), right_wall)
            self.ball_velocity.x *= -1
        # The ball collides with the upper wall
        if self.ball_position.y <= 0:
            self.ball_position.y = 0
            self.ball_velocity.y *= -1
        bottom = config.game.height - config.game.block_size
        self.ball_position.y = min(self.ball_position.y, bottom)

        # Update paddle
        prev_distance = self._distance_to_ball()
        self._move_paddle(action)
        closer_than_before = self._distance_to_ball() < prev_distance

        # Visualize
        if self.visualize:
            self._update_ui()
            self.clock.tick(config.game.initial_speed)

        # The ball is in the middle
        if self.ball_position.y < bottom:
            reward = (
                config.rewards.near_reward
                if closer_than_before
                else config.rewards.far_reward
            )
            return False, reward

        # The ball is caught by the paddle
        caught = (
            self.ball_position.x + config.game.block_size > self.paddle_x
            and self.ball_position.x < self.paddle_x + self.paddle_width
        )
        if caught:
            self.score += 1
            self.ball_position.y = bottom
            self.ball_velocity.y *= -1
            return False, config.rewards.top_reward

        # Game over
        return True, config.rewards.loss_reward

    def _update_ui(self) -> None:
        """Updates the user interface."""

        self.display.fill(config.game.black)
        pygame.draw.rect(
            self.display,
            config.game.white,
            pygame.Rect(
                self.paddle_x,
                config.game.height - config.game.block_size,
                self.paddle_width,
                config.game.block_size,
            ),
        )
        pygame.draw.rect(
            self.display,
            config.game.red,
            pygame.Rect(
                self.ball_position.x,
                self.ball_position.y,
                config.game.block_size,
                config.game.block_size,
            ),
        )
        score = pygame.font.Font(None, 36).render(
            f"Score: {self.score}", True, config.game.white
        )
        self.display.blit(score, (10, 10))
        pygame.display.flip()

    def game_to_tensor(self) -> torch.Tensor:
        """Transforms the game information into a tensor. The divisions are only for the
        numbers to be in the range [0, 1] (paddle and ball position) and [-1, 1] (ball
        velocity).

        Returns:
            Tensor with the game information.
        """

        return torch.tensor(
            [
                # Paddle position
                self.paddle_x / (config.game.width - self.paddle_width),
                # Ball position
                self.ball_position.x / (config.game.width - config.game.block_size),
                self.ball_position.y / (config.game.height - config.game.block_size),
                # Ball velocity
                self.ball_velocity.x / config.game.block_size,
                self.ball_velocity.y / config.game.block_size,
            ],
            dtype=torch.float32,
        )
