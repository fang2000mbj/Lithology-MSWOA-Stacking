"""Multi-strategy Whale Optimization Algorithm (MSWOA).

This module implements the four modifications described in Section 2.2 of the
manuscript "Intelligent lithology prediction while drilling using a stacking
ensemble optimized by a multi-strategy whale optimization algorithm":

    1. Tent-chaos initialization      -> better population coverage
    2. Non-linear convergence factor   -> a = 2 - 2*(t/T)**1.8
    3. Adaptive inertia weight         -> w = 0.4 + 0.5*(1 - t/T)
    4. Levy-flight perturbation        -> escape from local optima

The algorithm maximises a user-supplied objective (mean CV macro-F1) over a
seven-dimensional hyperparameter space.

NOTE ON FORMULAE: the manuscript typesets the convergence factor and inertia
weight in a compressed form (a = 2 - 2t/T^1.8 and w = 0.4 + 0.5(1 - t/T)).
The implementations below follow the standard multi-strategy WOA literature
(Zhou and Hao, 2025) and are the canonical reading of those expressions.
If the authors used a slightly different exponent placement, adjust the two
marked lines accordingly.
"""

from __future__ import annotations

import numpy as np

from .stacking import StackParams


# Seven hyperparameters, each with (lower, upper) bounds. Tree counts and
# depths are integers; C and gamma are searched on a log10 scale (Table 3).
BOUNDS = [
    (60, 300),      # 0  rf_n_estimators
    (3, 18),        # 1  rf_max_depth
    (60, 300),      # 2  xgb_n_estimators
    (3, 18),        # 3  xgb_max_depth
    (-2, 2),        # 4  log10(svm_C)        -> 0.01 .. 100
    (-3, 0),        # 5  log10(svm_gamma)    -> 0.001 .. 1
    (-2, 2),        # 6  log10(meta_C)       -> 0.01 .. 100
]
INT_DIMS = {0, 1, 2, 3}
LOG_DIMS = {4, 5, 6}


def tent_map(n, dim, rng):
    """Tent-chaos initialization: scatter the first generation over the domain.

    The tent map x_{k+1} = x_k / 0.5 for x_k < 0.5 else (1 - x_k) / 0.5
    produces a more uniform, ergodic population than uniform sampling and
    prevents early clustering in one sub-domain.
    """
    x = rng.random()
    seq = []
    # Discard an initial burn-in so the chaotic sequence忘 less correlated.
    for _ in range(100 + n * dim):
        x = x / 0.5 if x < 0.5 else (1.0 - x) / 0.5
        seq.append(x)
    seq = np.array(seq[100:])
    return seq.reshape(n, dim)


def levy_flight(dim, beta=1.5, rng=None):
    """Draw a random step from a heavy-tailed Levy distribution (Mantegna's method)."""
    rng = rng if rng is not None else np.random
    # sigma for the Mantegna algorithm.
    sigma = (
        np.exp(np.log(1.0 + beta) * 0.5)
        * np.exp(
            (beta - 1.0)
            * (
                np.log(2.0)
                + np.log(rng.random())
                - 0.5 * np.log(rng.chisquare(1.0))
            )
            / beta
        )
    )
    u = rng.normal(0.0, sigma, size=dim)
    v = rng.normal(0.0, 1.0, size=dim)
    return u / np.abs(v) ** (1.0 / beta)


def decode(position):
    """Map a whale position in [0,1]^7 to a StackParams object.

    Integer dimensions are rounded into their bounds; log dimensions are
    converted from a [0,1] coordinate to a log10 value inside the bounds.
    """
    pos = np.clip(np.asarray(position, dtype=float), 0.0, 1.0)
    real = np.zeros(len(BOUNDS))
    for d, (lo, hi) in enumerate(BOUNDS):
        real[d] = lo + pos[d] * (hi - lo)
    vals = {}
    for d in INT_DIMS:
        vals[d] = int(round(real[d]))
    for d in LOG_DIMS:
        lo, hi = BOUNDS[d]
        vals[d] = 10.0 ** (lo + pos[d] * (hi - lo))
    return StackParams(
        rf_n_estimators=vals[0],
        rf_max_depth=vals[1],
        xgb_n_estimators=vals[2],
        xgb_max_depth=vals[3],
        svm_C=vals[4],
        svm_gamma=vals[5],
        meta_C=vals[6],
    )


def optimize(objective, bounds=None, n_whales=20, max_iter=50,
             random_state=42, verbose=False):
    """Maximise ``objective(StackParams) -> float`` with the multi-strategy WOA.

    Parameters
    ----------
    objective : callable
        Accepts a StackParams and returns a scalar fitness to MAXIMISE, e.g.
        the mean macro-F1 of 3-fold cross-validation on a training subset.
    bounds : list, optional
        Per-dimension bounds in [0,1] coordinate space (defaults to BOUNDS).
    n_whales : int, default=20
        Number of search agents.
    max_iter : int, default=50
        Maximum number of iterations.
    random_state : int, default=42
        Random seed for reproducibility.
    verbose : bool, default=False
        If True print the best fitness at each iteration.

    Returns
    -------
    best_params : StackParams
        Best hyperparameter configuration found.
    best_score : float
        Fitness of the best configuration.
    convergence : list of float
        Best-so-far fitness at each iteration (for plotting Fig. 5).
    """
    bounds = bounds if bounds is not None else BOUNDS
    dim = len(bounds)
    rng = np.random.default_rng(random_state)

    # Strategy 1: tent-chaos initialization.
    positions = tent_map(n_whales, dim, rng)
    positions = np.clip(positions, 0.0, 1.0)

    fitness = np.full(n_whales, -np.inf)
    for i in range(n_whales):
        fitness[i] = objective(decode(positions[i]))

    best_idx = int(np.argmax(fitness))
    best_pos = positions[best_idx].copy()
    best_score = float(fitness[best_idx])
    convergence = [best_score]

    b = 1.0  # spiral constant

    for t in range(1, max_iter + 1):
        # Strategy 2: non-linear convergence factor a = 2 - 2*(t/T)**1.8.
        a = 2.0 - 2.0 * (t / max_iter) ** 1.8
        # Strategy 3: adaptive inertia weight w = 0.4 + 0.5*(1 - t/T).
        w = 0.4 + 0.5 * (1.0 - t / max_iter)

        for i in range(n_whales):
            r1, r2 = rng.random(), rng.random()
            A = 2.0 * a * r2 - a
            C = 2.0 * r1

            if abs(A) < 1.0:
                # Encircling prey (exploitation).
                D = np.abs(C * best_pos - positions[i])
                new_pos = best_pos - A * D
            else:
                # Search for prey (exploration) using a random whale.
                rand_idx = int(rng.integers(0, n_whales))
                D = np.abs(C * positions[rand_idx] - positions[i])
                new_pos = positions[rand_idx] - A * D

            # Spiral bubble-net updating (p = 0.5 switches between the two).
            p = rng.random()
            if p < 0.5:
                D2 = np.abs(best_pos - positions[i])
                l = rng.uniform(-1.0, 1.0)
                spiral = D2 * np.exp(b * l) * np.cos(2.0 * np.pi * l)
                new_pos = spiral + best_pos

            # Apply adaptive inertia weight to the inherited position.
            new_pos = w * positions[i] + (1.0 - w) * new_pos

            # Strategy 4: Levy-flight perturbation for escape from local optima.
            step = levy_flight(dim, rng=rng)
            step *= 0.1 * (1.0 - t / max_iter)
            new_pos = new_pos + step

            positions[i] = np.clip(new_pos, 0.0, 1.0)
            fitness[i] = objective(decode(positions[i]))

            if fitness[i] > best_score:
                best_score = float(fitness[i])
                best_pos = positions[i].copy()

        convergence.append(best_score)
        if verbose:
            print(f"Iter {t:3d}/{max_iter}  best macro-F1 = {best_score:.4f}")

    return decode(best_pos), best_score, convergence
