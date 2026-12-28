"""
Module for rebinning spatial dimensions.
Provides functionality to combine adjacent spatial pixels.
"""

from functools import reduce
from operator import or_

import scipp as sc


def _fold_blocks(data, factors: dict[str, int]):
    """Split each axis into its blocks and, as ``<dim>_to_sum``, the pixels inside a block."""
    for dim, factor in factors.items():
        if dim in data.dims:
            data = data.fold(dim=dim, dims=[dim, f"{dim}_to_sum"], shape=(-1, factor))
    return data


def _block_masks(data: sc.DataArray, factors: dict[str, int]) -> dict[str, sc.Variable]:
    """For each spatial mask, the blocks without a good pixel in which it masks at least one."""
    folded = {name: _fold_blocks(mask, factors) for name, mask in data.masks.items() if set(factors) & set(mask.dims)}
    if not folded:
        return {}
    no_good_pixel = reduce(or_, folded.values())
    for dim in factors:
        if f"{dim}_to_sum" in no_good_pixel.dims:
            no_good_pixel = no_good_pixel.all(f"{dim}_to_sum")
    masks = {}
    for name, mask in folded.items():
        for dim in factors:
            if f"{dim}_to_sum" in mask.dims:
                mask = mask.any(f"{dim}_to_sum")
        masks[name] = no_good_pixel & mask
    return masks


def spatial_factors(factor: int | tuple[int, int]) -> tuple[int, int]:
    """Return the ``(x, y)`` rebinning factors that one factor or a pair stands for.

    Raises
    ------
    ValueError
        If ``factor`` is not a positive integer or a tuple of two.
    """
    if isinstance(factor, int):
        factors = (factor, factor)
    elif isinstance(factor, tuple) and len(factor) == 2 and all(isinstance(f, int) for f in factor):
        factors = factor
    else:
        raise ValueError("Factor must be an integer or a tuple of two integers.")
    if min(factors) <= 0:
        raise ValueError("Rebinning factors must be positive integers.")
    return factors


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
        The summed counts. Each spatial mask marks the blocks without a good pixel to which it contributed;
        other masks are unchanged.
    """

    # Validate data has spatial dimensions
    if "x" not in data.dims or "y" not in data.dims:
        raise ValueError("Input data must have spatial dimensions 'x' and 'y'.")

    factor_x, factor_y = spatial_factors(factor)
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
    return result.assign_masks(_block_masks(data, {"x": factor_x, "y": factor_y}))
