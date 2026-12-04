"""Conditional Gaussian KDE mass on immutable 30 m forest cell centres.

No point binning, FFT, or kernel truncation is used. Spatial context selection
and training-year filtering belong to the caller and must precede this module.
The complete forest target, including baseline-covered and unreachable cells,
must be supplied before any residual-coverage optimisation.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

from contextlib import nullcontext
from collections.abc import Mapping
import math
import time

import numpy as np

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:  # Environment variables still govern newly loaded BLAS.
    threadpool_info = None
    threadpool_limits = None


def _integer_vector(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


def density_mass(
    forest_rows,
    forest_cols,
    grid_box,
    events_xy,
    h,
    block_rows=128,
    *,
    cell_size_m=30,
    epsilon=1e-6,
    max_x_kernel_bytes=128 * 1024**2,
    return_metadata=False,
):
    """Return Gaussian cell mass conditioned on the entire forest mask.

    ``forest_rows`` and ``forest_cols`` are local zero-based cell coordinates,
    unique and in increasing row-major order. ``grid_box`` is the immutable
    global-pixel (left, top, right, bottom) box, whose metric centres are
    ``((left+col+.5)*cell_size_m, -(top+row+.5)*cell_size_m)``.

    ``events_xy`` contains metric point coordinates, not raster indices. Every
    row contributes once, including repeated coordinates of retained records.
    The common 1/(n*2*pi*h**2) factor cancels under forest conditioning. Returned
    mass is ``(1-epsilon)*q/sum(q) + epsilon/n_forest``; baseline coverage is not
    removed or used to renormalise it.

    Row and event blocking affect only floating-point summation order. The
    event chunk is chosen to keep the X kernel at or below the memory budget.
    """
    started = time.perf_counter()
    rows = _integer_vector(forest_rows, "forest_rows")
    cols = _integer_vector(forest_cols, "forest_cols")
    if len(rows) != len(cols) or not len(rows):
        raise ValueError("forest mask must contain matching, nonempty row/column arrays")
    raw_box = np.asarray(grid_box)
    if raw_box.shape != (4,) or not np.isfinite(raw_box).all() or not np.equal(raw_box, np.floor(raw_box)).all():
        raise ValueError("grid_box must contain four finite integer global pixel coordinates")
    left, top, right, bottom = map(int, raw_box)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("grid_box must have positive width and height")
    if (rows < 0).any() or (rows >= height).any() or (cols < 0).any() or (cols >= width).any():
        raise ValueError("forest cell indices fall outside grid_box")
    # Avoid allocating an additional full-length flattened index vector.
    if len(rows) > 1:
        ordered = (rows[1:] > rows[:-1]) | ((rows[1:] == rows[:-1]) & (cols[1:] > cols[:-1]))
        if not ordered.all():
            raise ValueError("forest cell coordinates must be unique and sorted in row-major order")
    points = np.asarray(events_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("events_xy must contain at least one finite two-dimensional metric point")
    h = float(h)
    cell_size_m = float(cell_size_m)
    epsilon = float(epsilon)
    if not math.isfinite(h) or h <= 0 or not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("bandwidth and cell size must be finite and positive")
    if not math.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError("epsilon must lie in [0, 1)")
    if not isinstance(block_rows, (int, np.integer)) or block_rows < 1:
        raise ValueError("block_rows must be a positive integer")
    if not isinstance(max_x_kernel_bytes, (int, np.integer)) or max_x_kernel_bytes < width * 8:
        raise ValueError("X kernel budget must hold at least one event across the grid width")

    event_chunk = min(len(points), int(max_x_kernel_bytes) // (width * 8))
    x_centres = (left + np.arange(width, dtype=np.float64) + .5) * cell_size_m
    mass = np.zeros(len(rows), dtype=np.float64)
    inv_two_h2 = 1.0 / (2.0 * h * h)
    limiter = threadpool_limits(limits=1, user_api="blas") if threadpool_limits is not None else nullcontext()
    blas_configuration = []
    with limiter:
        if threadpool_info is not None:
            blas_configuration = [
                {key: item.get(key) for key in ("internal_api", "num_threads", "version")}
                for item in threadpool_info() if item.get("user_api") == "blas"
            ]
        for first in range(0, len(points), event_chunk):
            chunk = points[first:first+event_chunk]
            # In-place squaring and exponentiation avoid a second large X matrix.
            x_kernel = x_centres[None, :] - chunk[:, 0, None]
            np.square(x_kernel, out=x_kernel)
            x_kernel *= -inv_two_h2
            np.exp(x_kernel, out=x_kernel)
            for row0 in range(int(rows[0]), int(rows[-1])+1, int(block_rows)):
                row1 = min(row0 + int(block_rows), height)
                p0 = int(np.searchsorted(rows, row0, side="left"))
                p1 = int(np.searchsorted(rows, row1, side="left"))
                if p0 == p1:
                    continue
                y_centres = -(top + np.arange(row0, row1, dtype=np.float64) + .5) * cell_size_m
                y_kernel = y_centres[:, None] - chunk[None, :, 1]
                np.square(y_kernel, out=y_kernel)
                y_kernel *= -inv_two_h2
                np.exp(y_kernel, out=y_kernel)
                tile = y_kernel @ x_kernel
                mass[p0:p1] += tile[rows[p0:p1]-row0, cols[p0:p1]]
    if not np.isfinite(mass).all() or (mass < 0).any():
        raise FloatingPointError("Gaussian sums are nonfinite or negative")
    normalizer = float(mass.sum(dtype=np.float64))
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise FloatingPointError("No positive Gaussian mass reaches the forest; check units, extent and training points")
    # Divide first: reciprocal(normalizer) can overflow for a positive subnormal
    # Gaussian sum even when every conditional cell mass is well-defined.
    mass /= normalizer
    mass *= 1.0-epsilon
    mass += epsilon / len(mass)
    if not np.isclose(mass.sum(dtype=np.float64), 1.0, rtol=0, atol=2e-12):
        raise FloatingPointError("Conditional forest cell mass does not sum to one")
    metadata = {
        "method": "continuous_gaussian_sum_at_cell_centres_separable_float64",
        "point_binning": False,
        "FFT_used": False,
        "kernel_truncated": False,
        "normalization_domain": "entire_supplied_forest_mask_before_baseline_or_reachability_removal",
        "forest_cells": int(len(rows)),
        "training_records": int(len(points)),
        "bandwidth_m": h,
        "cell_size_m": cell_size_m,
        "uniform_mixture": epsilon,
        "unscaled_normalizer": normalizer,
        "probability_mass_sum": float(mass.sum(dtype=np.float64)),
        "minimum_cell_mass": float(mass.min()),
        "maximum_cell_mass": float(mass.max()),
        "block_rows": int(block_rows),
        "event_chunk_size": int(event_chunk),
        "event_chunks": int(math.ceil(len(points)/event_chunk)),
        "maximum_X_kernel_bytes": int(event_chunk*width*8),
        "BLAS_thread_limit_requested": 1,
        "runtime_threadpool_limit_available": threadpool_limits is not None,
        "BLAS_configuration_inside_limit": blas_configuration,
        "elapsed_seconds": time.perf_counter()-started,
    }
    return (mass, metadata) if return_metadata else mass


def select_bandwidth(scores: Mapping, *, tie_atol=1e-12):
    """Maximise held-out mean log cell mass, preferring wider tied bandwidths."""
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a nonempty mapping of bandwidth to finite validation score")
    tie_atol = float(tie_atol)
    if not math.isfinite(tie_atol) or tie_atol < 0:
        raise ValueError("tie tolerance must be finite and nonnegative")
    pairs = [(float(h), float(score)) for h, score in scores.items()]
    if any(not math.isfinite(h) or h <= 0 or not math.isfinite(score) for h, score in pairs):
        raise ValueError("bandwidths must be positive and validation scores finite")
    best = max(score for _, score in pairs)
    return max(h for h, score in pairs if best-score <= tie_atol)
