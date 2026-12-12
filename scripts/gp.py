"""Queried-only GP for the negative absolute band-gap error, in eV."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


class GapGP:
    def __init__(self, seed, refit_interval=10):
        if refit_interval < 1:
            raise ValueError("Expected a positive refit interval")
        self.seed = seed
        self.interval = refit_interval
        self.last_refit = 0

    def fit(self, X, gaps):
        """Pass the full, append-only query history on each update.

        Freeze scaling and target normalization between kernel optimizations
        to preserve the units of the cached kernel parameters.
        """
        if not X.index.is_unique or not X.index.equals(gaps.index) or X.empty:
            raise ValueError("Expected aligned unique queried IDs")
        if self.last_refit:
            if not X.iloc[:len(self.X)].equals(self.X) or not gaps.iloc[:len(self.gaps)].equals(self.gaps):
                raise ValueError("Query history must be append-only")
        y = -np.abs(gaps.to_numpy(dtype=float) - 1.4)
        refit = not self.last_refit or len(X) >= self.last_refit + self.interval
        if refit:
            scaler = StandardScaler().fit(X)
            center, scale = y.mean(), y.std() or 1.0
            kernel = (ConstantKernel(1.0, (1e-4, 1e4))
                      * Matern(10.0, (1e-2, 1e4), nu=2.5)
                      + WhiteKernel(0.01, (1e-6, 10.0)))
        else:
            scaler, center, scale = self.scaler, self.center, self.scale
            kernel = self.model.kernel_
        model = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-10, random_state=self.seed,
            optimizer="fmin_l_bfgs_b" if refit else None,
            n_restarts_optimizer=2 if refit else 0,
        )
        model.fit(scaler.transform(X), (y - center) / scale)
        self.model, self.scaler = model, scaler
        self.center, self.scale = center, scale
        self.X, self.gaps = X.copy(), gaps.copy()
        if refit:
            self.last_refit = len(X)
        return self

    def predict(self, X):
        """Return objective mean and predictive SD including white noise, in eV."""
        mean, std = self.model.predict(self.scaler.transform(X), return_std=True)
        return self.center + self.scale * mean, self.scale * std

    def predict_latent(self, X):
        """Return latent objective moments, removing WhiteKernel variance."""
        mean, sd = self.model.predict(self.scaler.transform(X), return_std=True)
        variance = sd**2 - self.model.kernel_.k2.noise_level
        return self.center + self.scale * mean, self.scale * np.sqrt(np.maximum(variance, 0))
