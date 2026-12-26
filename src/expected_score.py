"""Expected score of every aim point, for a board and a throw distribution."""

from functools import cached_property

import numpy as np
from scipy.fft import rfft2, irfft2, next_fast_len


class ExpectedScoreMap:
    """Expected score as a function of aim point, on a square grid."""

    def __init__(self, board, coords, values):

        self.board = board
        self.coords = coords
        self.values = values            # values[iy, ix] at (coords[ix], coords[iy])
        self.resolution = coords[1] - coords[0]

    @cached_property
    def optimal_aim(self):
        """(x, y, expected score) of the best aim point on the board."""

        X, Y = np.meshgrid(self.coords, self.coords)

        candidates = np.where(
            self.board.contains(X, Y), self.values, -np.inf
        )

        iy, ix = np.unravel_index(
            np.argmax(candidates), candidates.shape
        )

        return self.coords[ix], self.coords[iy], self.values[iy, ix]

    @cached_property
    def on_board_values(self):
        """Values with points off the board set to NaN (for display)."""

        X, Y = np.meshgrid(self.coords, self.coords)

        return np.where(self.board.contains(X, Y), self.values, np.nan)

    def at(self, x, y):
        """Bilinearly interpolated expected score when aiming at (x, y)."""

        ix = (x - self.coords[0]) / self.resolution
        iy = (y - self.coords[0]) / self.resolution

        if (
            ix < 0 or iy < 0 or
            ix > len(self.coords) - 1 or
            iy > len(self.coords) - 1
        ):
            raise ValueError("Aim point outside computed grid")

        x0 = int(np.floor(ix))
        y0 = int(np.floor(iy))

        x1 = min(x0 + 1, len(self.coords) - 1)
        y1 = min(y0 + 1, len(self.coords) - 1)

        dx = ix - x0
        dy = iy - y0

        v = self.values

        return (
            v[y0, x0] * (1 - dx) * (1 - dy)
            + v[y0, x1] * dx * (1 - dy)
            + v[y1, x0] * (1 - dx) * dy
            + v[y1, x1] * dx * dy
        )


class ExpectedScoreCalculator:
    """
    Convolves a board's score map with a throw distribution (via FFT).

    The score map is zero outside the board, so a grid covering just the
    board is exact for every aim point on the board. The score map FFT is
    cached and reused across distributions with the same kernel size.
    """

    def __init__(self, board, resolution=1.0, truncate=5):

        self.board = board
        self.resolution = resolution
        self.truncate = truncate

        self.coords, self.scores = board.score_map(resolution)

        self._fft_shape = None
        self._score_fft = None

    def compute(self, distribution):
        """Return the ExpectedScoreMap for a throw distribution."""

        kernel = distribution.kernel(self.resolution, self.truncate)

        shape = (
            next_fast_len(self.scores.shape[0] + kernel.shape[0] - 1),
            next_fast_len(self.scores.shape[1] + kernel.shape[1] - 1),
        )

        if shape != self._fft_shape:
            self._fft_shape = shape
            self._score_fft = rfft2(self.scores, shape)

        full = irfft2(
            self._score_fft * rfft2(kernel, shape),
            shape
        )

        full = full[
            :self.scores.shape[0] + kernel.shape[0] - 1,
            :self.scores.shape[1] + kernel.shape[1] - 1
        ]

        ry = kernel.shape[0] // 2
        rx = kernel.shape[1] // 2

        values = full[
            ry:ry + self.scores.shape[0],
            rx:rx + self.scores.shape[1]
        ]

        return ExpectedScoreMap(self.board, self.coords, values)

    def optimal_aims(self, distributions):
        """(x, y, expected score) of the optimal aim for each distribution."""

        return [self.compute(d).optimal_aim for d in distributions]
