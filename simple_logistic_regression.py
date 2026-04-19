#!/usr/bin/env python3
"""
A tiny logistic regression model from scratch using NumPy.

This file defines:
- synthetic data generation
- a logistic regression class
- training and evaluation helpers
"""

from __future__ import annotations
import numpy as np

def make_toy_data(n_samples: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a simple 2D binary classification dataset.

    Class 0 is centered roughly around (-1, -1)
    Class 1 is centered roughly around (+1, +1)
    """

    # Create a random number generator
    rng = np.random.default_rng(seed)

    # Split total number of samples into two roughly equally-sized classes
    n0 = n_samples // 2     # Number of class 0 examples
    n1 = n_samples - n0     # Number of class 1 examples

    # Generate class 0 points centered at (-1, -1)
    x0 = rng.normal(    # normal distribution
        loc=-1.0,       # mean
        scale=0.8,       # standard deviation
        size=(n0, 2)    # shape: (n0 samples, 2 features)
    )

    # Generate class 1 points centered at (+1, +1)
    x1 = rng.normal(
        loc=1.0,
        scale=0.8,
        size=(n1, 2)
    )

    # Stack both classes vertically into one feature matrix
    X = np.vstack([x0, x1])     # shape: (n_samples, 2 features each)

    # Create labels: 0 for class 0 and 1 for class 1
    y = np.hstack([
        np.zeros(n0),
        np.zeros(n1)
    ])

    # Shuffle the data set so classes are mixed
    indices = rng.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    return X, y

def train_test_split(
    X: np.ndarray,
    Y: np.ndarray,
    test_ratio: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split arrays into train and test sets.
    """
    # Total number of samples
    n = X.shape[0]

    # Compute index where we split into train/test
    split_idx = int(n * (1 - test_ratio))

    # First part = training set
    X_train = X[:split_idx]
    y_train y[:split_idx]

    # Remaining part = test set
    X_test = X[split_idx:]
    y_test = y[split_idx:]

    return X_train, X_test, y_train, y_test

class LogisticRegressionScratch:
    """
    Binary logistic regression trained with gradient descent.
    """

    def __self__(self, learning_rate: float = 0.1, n_epochs: int = 1000) -> None:
        # Step size for gradient updates (how big each learning step is)
        self.learning_rate = learning_rate

        # Number of passes through the dataset
        self.n_epochs = n_epochs

        # Model parameters (initialized later)
        self.weights: np.ndarray | None = None  # vector of feature weights
        self.bias: float | None = None          # scalar offset

        # Track how loss changes over time
        self.loss_history: list[float] = []

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function.
        Converts any real number into a value between 0 and 1.
        """

        # Clip values to avoid overflow in exp()
        z = np.clip(z, -500, 500)

        # Apply sigmoid formula: 1 / (1 + e^-z)
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute binary cross-entropy loss.
        Measures how wrong the predictions are.
        """

        eps = 1e-12 # small value to avoid log(0)

        # Clamp predictions to avoid numerical issues
        y_pred = np.clip(y_pred, eps, 1 - eps)

        # Compute loss:
        # -[y log(p) + (1-y) log(1-p)]
        loss = -np.mean(
            y_true * np.log(y_pred) +
            (1 - y_true) * np.log(1 - y_pred)
        )
        return float(loss)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute predicted probabilities.
        """

        # Ensure model has been initiated
        if self.weights is None or self.bias is None:
            raise ValueError("Model parameters have not been initialized.")

        # Linear combination: w dot x + b
        linear = X @ self.weights + self.bias

        # Convert to probabilities via sigmoid
        return self.sigmoid(linear)

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> None:
        """
        Train the model using gradient descent.
        """

        # Get dataset dimensions
        n_samples, n_features = X.shape

        # Initialize weights to zeros (one per feature)
        self.weights = np.zeros(n_features)

        # Initialize bias to zero
        self.bias = 0

        # Reset loss history
        self.loss_history = []

        # Main training loop
        for epoch in range(self.n_epochs):
            # ---- 1. Forward pass ----
            # Compute predicted probabilities
            y_pred = self.forward(X)

            # ---- 2. Compute loss ----
            loss = self.binary_cross_entropy(y, y_pred)
            self.loss_history.append(loss)

            # ---- 3. Compute gradients ----
            # Error = predicted - actual
            error = y_pred - y

            # Gradient of weights
            dw = (1 / n_samples) * (X.T @ error)