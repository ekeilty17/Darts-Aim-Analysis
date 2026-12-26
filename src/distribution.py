"""Models of how a player's throws scatter around the aim point."""

import numpy as np


class Gaussian2D:
    """
    Zero-mean 2D Gaussian describing the error of a throw (landing point
    minus aim point), defined by its 2x2 covariance matrix (mm^2).
    """

    def __init__(self, cov):

        self.cov = np.array(cov, dtype=float)

        # Raises LinAlgError unless the covariance is positive definite
        self._chol = np.linalg.cholesky(self.cov)

    @classmethod
    def from_sigmas(cls, sigma_x, sigma_y, rho=0.0):
        """Build from per-axis standard deviations and correlation."""

        c = rho * sigma_x * sigma_y

        return cls([
            [sigma_x ** 2, c],
            [c, sigma_y ** 2],
        ])

    @classmethod
    def fit(cls, points):
        """
        Fit to sampled landing points (n x 2, mm).

        Returns (mean, distribution): the sample mean, and the distribution
        of the scatter about it (sample covariance), so the fitted
        distribution is zero-mean like any other Gaussian2D. Raises
        LinAlgError if the points don't span two dimensions (e.g. fewer
        than 3 points, or all in a line).
        """

        points = np.asarray(points, dtype=float)

        if len(points) < 3:
            raise np.linalg.LinAlgError("need at least 3 points")

        return points.mean(axis=0), cls(np.cov(points.T))

    @classmethod
    def isotropic(cls, sigma):
        return cls.from_sigmas(sigma, sigma)

    @property
    def rms_sigma(self):
        """
        Overall spread: sqrt(trace(cov) / 2), the root-mean-square of the
        two axis standard deviations. Equals sigma for an isotropic
        distribution, and is unchanged by rotating the distribution.
        """

        return float(np.sqrt(np.trace(self.cov) / 2))

    def scaled(self, factor):
        """Same shape with every standard deviation multiplied by `factor`."""

        return type(self)(self.cov * factor ** 2)

    def kernel(self, resolution, truncate=5):
        """Normalized pdf sampled on a square grid of spacing `resolution`."""

        sigma_max = np.sqrt(np.linalg.eigvalsh(self.cov).max())          # in general the gaussian will be a rotated ellipse. This computes the length of the widest axis via the eigenvalues of the covariance matrix
        radius = int(np.ceil(truncate * sigma_max / resolution))    # Computes how many grid points we need from the center

        axis = np.arange(-radius, radius + 1) * resolution
        X, Y = np.meshgrid(axis, axis)
        P = np.linalg.inv(self.cov)

        # bivariate Gaussian PDF: exp( -(1/2) [x y] Sigma^{-1} [x y]^T )
        mahalanobis_distance_squared = (P[0, 0] * X ** 2) + (2 * P[0, 1] * X * Y) + (P[1, 1] * Y ** 2)
        kernel = np.exp(
            -0.5 * mahalanobis_distance_squared
        )

        return kernel / kernel.sum()

    def contour(self, center, k, n=181):
        """Points on the k-sigma contour of this distribution about `center`."""

        t = np.linspace(0, 2 * np.pi, n)
        pts = k * self._chol @ np.vstack([np.cos(t), np.sin(t)])

        return center[0] + pts[0], center[1] + pts[1]
