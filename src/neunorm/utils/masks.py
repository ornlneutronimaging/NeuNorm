"""
Combining scipp masks into one boolean array.

Three places need the same thing — every mask on an array, OR-ed together and broadcast **by
dimension name** so a 2-D ``(y, x)`` dead-pixel mask expands correctly over a ``(tof, x, y)`` stack
whatever order the dims come in. They had grown three copies of the loop.

The one real difference between them is what to do with a mask carrying a dim the target does not
have, so that is the only knob: a reduction whose spatial axes are already gone wants such a mask
skipped, while an image writer flattening masks for export wants to hear about it rather than
silently drop a mask from the file it is writing.
"""

from typing import Mapping, Optional

import numpy as np
import scipp as sc


def combined_mask(
    sizes: Mapping[str, int],
    masks: Mapping[str, sc.Variable],
    *,
    skip_mismatched: bool = False,
) -> Optional[np.ndarray]:
    """One boolean array, ``True`` wherever any mask flags the element.

    Parameters
    ----------
    sizes : Mapping[str, int]
        The target shape, as a scipp ``sizes`` mapping. Masks are broadcast into it by dim name.
    masks : Mapping[str, sc.Variable]
        The masks to combine, e.g. ``data.masks``.
    skip_mismatched : bool, optional
        With ``True``, a mask carrying a dim that ``sizes`` does not have is skipped: it is
        meaningful to its own array but cannot select anything here. With the default ``False`` such
        a mask reaches :func:`scipp.broadcast` and raises, which is what a caller wants when
        silently dropping a mask would lose information.

    Returns
    -------
    Optional[np.ndarray]
        The combined mask, or ``None`` when no mask contributes — which lets a caller skip work
        rather than carry an all-``False`` array around.

    Examples
    --------
    >>> import numpy as np, scipp as sc
    >>> data = sc.DataArray(sc.array(dims=["tof", "y", "x"], values=np.zeros((2, 3, 3))))
    >>> data.masks["dead"] = sc.array(dims=["y", "x"], values=np.eye(3, dtype=bool))
    >>> combined_mask(data.sizes, data.masks).shape
    (2, 3, 3)
    >>> combined_mask(data.sizes, {}) is None
    True
    """
    selected = [mask for mask in masks.values() if not skip_mismatched or set(mask.dims) <= set(sizes)]
    if not selected:
        return None
    combined = np.zeros(tuple(sizes.values()), dtype=bool)
    for mask in selected:
        combined |= sc.broadcast(mask, sizes=sizes).values
    return combined


def is_pixel_mask(mask: sc.Variable) -> bool:
    """Whether a mask selects pixels, rather than whole images or bins."""
    return bool({"x", "y"} & set(mask.dims))


def unique_mask_name(existing, base: str) -> str:
    """A mask name not colliding with ``existing`` (a same-named user mask must never be replaced)."""
    name = base
    i = 1
    while name in existing:
        name = f"{base}_{i}"
        i += 1
    return name


def symmetrize_masks(sample: sc.DataArray, ob: sc.DataArray) -> tuple[sc.DataArray, sc.DataArray]:
    """Give sample and open beam the same masks, so that their region means cover the same pixels.

    A region mean divides by its own count of unmasked pixels, so a pixel masked on one side only
    biases the ratio of two means.

    Parameters
    ----------
    sample : sc.DataArray
        Sample counts.
    ob : sc.DataArray
        Open-beam counts, with the same dims as ``sample``.

    Returns
    -------
    tuple[sc.DataArray, sc.DataArray]
        Shallow copies that share the data buffers and carry the union of both sides' masks. The
        inputs are not changed. Where one side masks pixels and the other whole images under one name,
        the pixel mask is renamed to ``<name>_pixels``.

    Raises
    ------
    ValueError
        If a mask has a dimension that one of the two arrays lacks.
    """
    out_sample = sample.copy(deep=False)
    out_ob = ob.copy(deep=False)
    names = dict.fromkeys([*sample.masks, *ob.masks])
    taken = set(names)
    for name in names:
        found = [data.masks[name] for data in (sample, ob) if name in data.masks]
        pixels = [mask for mask in found if is_pixel_mask(mask)]
        flags = [mask for mask in found if not is_pixel_mask(mask)]
        shared = {name: flags or pixels}
        if flags and pixels:
            pixel_name = unique_mask_name(taken, f"{name}_pixels")
            taken.add(pixel_name)
            shared[pixel_name] = pixels
        for shared_name, masks in shared.items():
            combined = masks[0] if len(masks) == 1 or sc.identical(*masks) else masks[0] | masks[1]
            for target, source in ((out_sample, sample), (out_ob, ob)):
                if not set(combined.dims) <= set(source.dims):
                    raise ValueError(
                        f"cannot symmetrize mask '{name}' with dims {combined.dims} onto an array with "
                        f"dims {source.dims}: sample and open beam must have the same dims at this point"
                    )
                target.masks[shared_name] = combined
    return out_sample, out_ob
