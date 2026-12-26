"""Dartboard geometry and per-point scoring."""

from dataclasses import dataclass

import numpy as np

# clockwise starting at the rightmost segment (so the trig math is the nicest)
STANDARD_SEGMENTS = (
    6, 13, 4, 18, 1, 20, 5, 12, 9, 14,
    11, 8, 16, 7, 19, 3, 17, 2, 15, 10,
)


@dataclass(frozen=True)
class Dartboard:
    """A dartboard. All lengths are in millimeters; defaults are standard."""

    segments: tuple = STANDARD_SEGMENTS
    bull_radius: float = 6.35            # inner bullseye (50)
    outer_bull_radius: float = 16        # outer bullseye (25)
    triple_outer_radius: float = 107
    triple_width: float = 8
    outer_radius: float = 170            # outer edge of the double ring / outer edge of the board
    double_width: float = 8
    rotation: float = -2 * np.pi / len(STANDARD_SEGMENTS)

    @property
    def triple_inner_radius(self):
        return self.triple_outer_radius - self.triple_width

    @property
    def double_inner_radius(self):
        return self.outer_radius - self.double_width

    @property
    def ring_radii(self):
        """All ring radii (R1..R6), innermost first."""
        return (
            self.bull_radius,
            self.outer_bull_radius,
            self.triple_inner_radius,
            self.triple_outer_radius,
            self.double_inner_radius,
            self.outer_radius,
        )

    @property
    def label_radius(self):
        """Radius at which segment numbers are drawn."""
        return (self.triple_outer_radius + self.double_inner_radius) / 2

    @property
    def segment_width(self):
        return 2 * np.pi / len(self.segments)

    @property
    def boundary_angles(self):
        """Angles of the wires separating adjacent segments."""
        i = np.arange(len(self.segments))
        return (i + 0.5) * self.segment_width + self.rotation

    @property
    def label_angles(self):
        """Angles at which segment numbers are drawn."""
        i = np.arange(len(self.segments))
        return (i + 1) * self.segment_width + self.rotation

    def contains(self, x, y):
        """True where (x, y) is on the scoring area of the board."""
        return np.asarray(x) ** 2 + np.asarray(y) ** 2 <= self.outer_radius ** 2

    def score(self, x, y):
        """
        Score of a dart landing at a single point (x, y).
        """

        segments = np.asarray(self.segments)

        # radius and angle
        R = np.hypot(x, y)                                                  # r^2 = x^2 + y^2
        T = (np.arctan2(y, x) - self.rotation) % (2 * np.pi)                # tan(theta) = y / x

        # Segment value
        index = int(np.floor(
            len(segments) / (2 * np.pi) * T - 0.5                           # mapping theta to segment index
        )) % len(segments)

        value = segments[index]                                             # numerical value of the segment, e.g. 

        # Multiplier
        if self.double_inner_radius <= R < self.outer_radius:               # double
            multiplier = 2
        elif self.triple_inner_radius <= R < self.triple_outer_radius:      # triple
            multiplier = 3
        elif (R < self.outer_bull_radius) or (R >= self.outer_radius):      # bullseye or outside the board
            multiplier = 0                                                  # set to 0 for bullseye since that value is handled by `bullseye`
        else:
            multiplier = 1

        # Bullseye
        if R < self.bull_radius:
            bullseye = 50
        elif self.bull_radius <= R < self.outer_bull_radius:
            bullseye = 25
        else:
            bullseye = 0
        
        return multiplier * value + bullseye


    def score_map(self, resolution=0.5, padding=0):
        """
        Score of a dart landing at each point of a square grid.

        Returns (coords, scores): `coords` are the 1D grid coordinates (mm)
        used for both axes, and `scores[iy, ix]` is the score at
        (coords[ix], coords[iy]).
        """

        segments = np.asarray(self.segments)

        limit = self.outer_radius + padding

        coords = np.arange(
            -limit, limit + resolution * 0.5, resolution
        )

        X, Y = np.meshgrid(coords, coords)

        R = np.hypot(X, Y)                                   # r^2 = x^2 + y^2
        T = (np.arctan2(Y, X) - self.rotation) % (2 * np.pi)    # tan(theta) = y / x

        indices = np.floor(                           # mapping theta to segment index
            len(segments) / (2 * np.pi) * T - 0.5
        ).astype(int) % len(segments)

        values = segments[indices]    # numerical value of the segment, e.g. 19

        M = np.ones_like(R)                                  # M = "multiplier"
        M[(R >= self.double_inner_radius) & (R < self.outer_radius)] = 2
        M[(R >= self.triple_inner_radius) & (R < self.triple_outer_radius)] = 3
        M[(R < self.outer_bull_radius) | (R >= self.outer_radius)] = 0

        B = np.zeros_like(R)                                 # B = "Bullseye"
        B[R < self.bull_radius] = 50
        B[(R >= self.bull_radius) & (R < self.outer_bull_radius)] = 25

        scores = M * values + B
        scores[R >= self.outer_radius] = 0

        return coords, scores
