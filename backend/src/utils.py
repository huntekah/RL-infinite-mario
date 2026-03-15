"""Utility functions and classes."""
import numpy as np


class RewardCalculator:
    """Calculates rewards based on game state changes."""

    def __init__(self):
        self.last_x = 0.0

    def calculate_reward(self, current_x: float, current_y: float,
                         old_x: float, old_y: float,
                         tile_at_position: int) -> float:
        """Calculate reward for Mario's actions."""
        reward = 0.0

        # Progress reward (+1 for moving right)
        if current_x > old_x:
            reward += (current_x - old_x) * 0.1

        # Distance traveled
        if abs(current_x - self.last_x) > 0.5:
            reward += 0.1
            self.last_x = current_x

        # Death penalty (-100 for falling)
        if current_y > 350:  # Fell off the bottom of screen
            reward -= 100

        # Standing still penalty (encourages movement)
        if abs(current_x - old_x) < 0.1:
            reward -= 0.01

        return reward


def extract_observation_chunk(chunk_id: int, mario_x: float, mario_y: float,
                             generator):
    """Extract observation grid centered on Mario."""
    # Generate chunk for observation
    chunk = generator.map_gen.generate_chunk(chunk_id)

    obs_grid = generator.get_observation_grid(
        chunk, mario_x, mario_y, radius=5  # 11x11 grid
    )

    return obs_grid


class InputValidator:
    """Validates and processes input actions."""

    VALID_ACTIONS = {
        "idle": (False, False, False),
        "left": (True, False, False),
        "right": (False, True, False),
        "jump": (False, False, True),
        "left_jump": (True, False, True),
        "right_jump": (False, True, True),
    }

    @classmethod
    def validate_action(cls, action: list) -> bool:
        """Validate that action is within valid set."""
        if len(action) != 3:
            return False

        left, right, jump = action

        # Can't go both directions
        if left and right:
            return False

        # Valid combinations
        valid_combos = [
            (False, False, False),  # Idle
            (True, False, False),   # Left
            (False, True, False),   # Right
            (False, False, True),   # Jump
            (True, False, True),    # Left + Jump
            (False, True, True),    # Right + Jump
        ]

        return (left, right, jump) in valid_combos


def flatten_observation(obs_grid: np.ndarray) -> np.ndarray:
    """Flatten observation grid and add velocity info."""
    flat = obs_grid.flatten()

    # Add velocity (would come from Mario's physics state)
    velocities = np.array([0.0, 0.0])  # vx, vy

    return np.concatenate([flat, velocities]).astype(np.float32)


def create_observation_matrix(grid_size: int = 11):
    """Create a matrix to display observation grid."""
    colors = {
        0: (0, 0, 0, 0),
        1: (139, 69, 19),
        2: (205, 133, 63),
        3: (255, 215, 0),
        4: (34, 139, 34),
        5: (0, 100, 0),
        6: (34, 139, 34),
        7: (165, 42, 42),
        8: (75, 0, 130),
        9: (255, 215, 0),
    }

    matrix = []
    for row in range(grid_size):
        for col in range(grid_size):
            matrix.append(colors.get(row * grid_size + col % grid_size, (0, 0, 0)))

    return matrix
