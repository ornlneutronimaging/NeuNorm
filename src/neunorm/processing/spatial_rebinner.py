"""
Module for rebinning spatial dimensions.
Provides functionality to combine adjacent spatial pixels.
"""

from functools import reduce
from operator import or_

import scipp as sc


def rebin_spatial(data: sc.DataArray, factor: int | tuple[int, int]) -> sc.DataArray:
    """Bin NxN spatial pixels. Trade-off: lose spatial resolution.

    Bin NxN spatial pixels by summing counts
    Support 2D, 3D, and 4D arrays (preserve other dimensions)
    Propagate variance correctly
    Handle edge cases (non-divisible dimensions)

    A masked pixel is left out of the sum and its variance, and the sum is not scaled up for it. Give two
    stacks the same masks before their ratio is taken. A block is masked when no good pixel is left.

    Parameters
    ----------
    data : sc.DataArray
        Input data with spatial dimensions 'x' and 'y'.
    factor : int or tuple[int, int]
        Number of adjacent pixels to combine in x and y directions.
        If a single integer is provided, it is used for both dimensions.

    Returns
    -------
    sc.DataArray
        The summed counts. A mask over ``x`` and ``y`` marks the blocks without a good pixel to which it
        contributed.
    """

    # Validate data has spatial dimensions
    if "x" not in data.dims or "y" not in data.dims:
        raise ValueError("Input data must have spatial dimensions 'x' and 'y'.")

    # Validate factor and determine factor_x and factor_y
    if isinstance(factor, int):
        factor_x = factor_y = factor
    elif isinstance(factor, tuple) and len(factor) == 2 and all(isinstance(f, int) for f in factor):
        factor_x, factor_y = factor
    else:
        raise ValueError("Factor must be an integer or a tuple of two integers.")

    if factor_x <= 0 or factor_y <= 0:
        raise ValueError("Rebinning factors must be positive integers.")

    if factor_x == 1 and factor_y == 1:
        return data  # No rebinning needed

    # check that they are divisible, if not raise an error
    x_size = data.sizes["x"]
    y_size = data.sizes["y"]

    if x_size < factor_x or y_size < factor_y:
        raise ValueError("Rebinning factors must be less than or equal to the number of pixels in each dimension.")
    if x_size % factor_x != 0 or y_size % factor_y != 0:
        raise ValueError("Rebinning factors must divide the number of pixels in each dimension.")

    # Rebin spatial dimensions by summing over the specified factors.
    # Use fold and sum to rebin the spatial dimensions.
    result = (
        data.fold(dim="x", dims=["x", "x_to_sum"], shape=(-1, factor_x))
        .sum("x_to_sum")
        .fold(dim="y", dims=["y", "y_to_sum"], shape=(-1, factor_y))
        .sum("y_to_sum")
    )
    # A mask marks the blocks without a good pixel in which it masks at least one.
    blocks = {
        name: mask.fold(dim="x", dims=["x", "x_to_sum"], shape=(-1, factor_x)).fold(
            dim="y", dims=["y", "y_to_sum"], shape=(-1, factor_y)
        )
        for name, mask in data.masks.items()
        if {"x", "y"} <= set(mask.dims)
    }
    if blocks:
        no_good_pixel = reduce(or_, blocks.values()).all("x_to_sum").all("y_to_sum")
        for name, mask in blocks.items():
            result.masks[name] = no_good_pixel & mask.any("x_to_sum").any("y_to_sum")
    return result
