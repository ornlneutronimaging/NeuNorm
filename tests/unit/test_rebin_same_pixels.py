"""``rebin_by_spatial``: sample and open beam sum the same good pixels of every block."""

import h5py
import numpy as np
import pytest
import scipp as sc
from loguru import logger
from PIL import Image
from test_progress_pipelines import _venus_metadata_nexus

from neunorm.data_models.moving_window import MovingWindow
from neunorm.data_models.tof import BinningConfig
from neunorm.pipelines.venus_tpx3_event import run_venus_tpx3_event_pipeline
from neunorm.pipelines.venus_tpx3_histogram import run_venus_tpx3_histogram_pipeline
from neunorm.processing.spatial_rebinner import rebin_spatial

_SIZE = 16
_FRAMES = 4
_COUNTS = 250  # open-beam counts per pixel and frame, 1000 in total
_CHARGE = 1000
_PC_UNCERTAINTY = 0.005
_HOT = (5, 9)


def _images(bad):
    """Sample (transmission 0.5) and open-beam counts per frame, with the bad pixels in both."""
    ob = np.full((_SIZE, _SIZE), _COUNTS)
    sample = ob // 2
    for pixel, factor in bad.items():
        ob[pixel] = round(factor * _COUNTS)
        sample[pixel] = round(factor * _COUNTS / 2)
    return {"sample": sample, "ob": ob}


def _run_histogram(tmp_path, images, **options):
    kwargs = {}
    for family, image in images.items():
        tiffs = [tmp_path / f"{family}_{i}.tiff" for i in range(_FRAMES)]
        for path in tiffs:
            Image.fromarray(image.astype(np.float32)).save(path)
        kwargs[f"{family}_tiff_paths"] = [tiffs]
        kwargs[f"{family}_hdf5_paths"] = [
            _venus_metadata_nexus(tmp_path / f"{family}.nxs.h5", _CHARGE, tof_bins=_FRAMES)
        ]
    return run_venus_tpx3_histogram_pipeline(output_path=tmp_path / "out.hdf5", **kwargs, **options)


def _run_event(tmp_path, images, **options):
    paths = {}
    for family, image in images.items():
        paths[family] = _venus_metadata_nexus(tmp_path / f"{family}.nxs.h5", _CHARGE, tof_bins=_FRAMES)
        event_id = np.repeat(np.arange(_SIZE * _SIZE) + 1_000_000, image.ravel())
        with h5py.File(paths[family], "a") as file:
            bank = file["entry"].create_group("bank100_events")
            bank.create_dataset("event_id", data=np.tile(event_id, _FRAMES), dtype=np.int32)
            bank.create_dataset("event_time_offset", data=np.repeat(102 + 5 * np.arange(_FRAMES), event_id.size))
    return run_venus_tpx3_event_pipeline(
        [paths["sample"]],
        [paths["ob"]],
        binning=BinningConfig(bins=_FRAMES, bin_space="tof", tof_range=(100_000, 120_000), use_log_bin=False),
        output_path=tmp_path / "out.hdf5",
        detector_shape=(_SIZE, _SIZE),
        **options,
    )


_MODES = pytest.mark.parametrize("run", [_run_histogram, _run_event], ids=["histogram", "event"])


def _image(result, frame=0):
    """One output frame and its variances and combined mask, as ``(y, x)``."""
    result = result.transpose(["tof", "y", "x"])
    mask = np.zeros(result.shape[1:], dtype=bool)
    for m in result.masks.values():
        mask |= m.transpose(["y", "x"]).values
    return result.values[frame], result.variances[frame], mask


@_MODES
@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("brightness", [1.4, 3, 30])
def test_a_hot_pixel_leaves_both_sums(tmp_path, run, factor, brightness):
    """In a 2x2 block the result would be 0.34, 0.25 and 0.05 where the transmission is 0.5."""
    values, variances, mask = _image(run(tmp_path, _images({_HOT: brightness}), rebin_by_spatial=factor))

    assert not mask.any()
    np.testing.assert_allclose(values, 0.5, rtol=1e-6)

    good = np.full((_SIZE // factor, _SIZE // factor), factor**2)
    good[_HOT[0] // factor, _HOT[1] // factor] -= 1
    counted = 1 / (good * (_COUNTS // 2)) + 1 / (good * _COUNTS)
    np.testing.assert_allclose(variances, 0.25 * (counted + 2 * _PC_UNCERTAINTY**2), rtol=1e-4)


@_MODES
def test_only_a_block_without_a_good_pixel_is_masked(tmp_path, run):
    bad = {(4, 8): 30, (4, 9): 0, (5, 8): 30, (5, 9): 0}  # block (2, 4): two hot, two dead
    bad.update({(0, 0): 30, (0, 1): 30, (1, 0): 30})  # block (0, 0): one good pixel

    values, _, mask = _image(run(tmp_path, _images(bad), rebin_by_spatial=2))

    expected = np.zeros((8, 8), dtype=bool)
    expected[2, 4] = True
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(values[~mask], 0.5, rtol=1e-6)


@pytest.mark.parametrize(
    "option", [{"spectrum_roi": (2, 1, 7, 5)}, {"moving_window": MovingWindow(x=3, y=3)}], ids=["spectrum", "window"]
)
def test_regions_and_windows_over_a_rebinned_hot_pixel(tmp_path, option):
    result = _run_histogram(tmp_path, _images({_HOT: 30}), rebin_by_spatial=2, **option)

    np.testing.assert_allclose(result.values, 0.5, rtol=1e-6)


def test_a_window_fills_a_block_without_a_good_pixel_and_keeps_its_mask(tmp_path):
    bad = dict.fromkeys([(4, 8), (4, 9), (5, 8), (5, 9)], 30)
    images = _images(bad)

    values, _, mask = _image(_run_histogram(tmp_path, images, rebin_by_spatial=2, moving_window=MovingWindow(x=3, y=3)))

    expected = np.zeros((8, 8), dtype=bool)
    expected[2, 4] = True
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(values, 0.5, rtol=1e-6)


@_MODES
def test_a_spectrum_over_different_blocks_weights_every_good_pixel_alike(tmp_path, run):
    """Blocks of transmission 0.2 and 0.8, where one pixel of four is good in the first."""
    images = _images({})
    images["sample"][:, :8] = _COUNTS // 5
    images["sample"][:, 8:] = 4 * _COUNTS // 5
    for pixel in [(4, 6), (4, 7), (5, 6)]:
        images["ob"][pixel] *= 30
        images["sample"][pixel] *= 30

    blocks = run(tmp_path, images, rebin_by_spatial=2, spectrum_roi=(3, 2, 5, 3))

    np.testing.assert_allclose(blocks.values, (0.2 + 4 * 0.8) / 5, rtol=1e-6)


@_MODES
@pytest.mark.parametrize("factor", [1, (1, 1)])
@pytest.mark.parametrize(
    "options",
    [{}, {"spectrum_roi": (0, 0, 16, 16)}, {"moving_window": MovingWindow(x=3, y=3)}],
    ids=["image", "spectrum", "window"],
)
def test_a_factor_of_one_is_no_factor(tmp_path, run, factor, options):
    """Five good pixels give 5 counts per frame, too few for one frame; a hot pixel would hide that."""
    image = np.zeros((_SIZE, _SIZE), dtype=int)
    image[3, 3:8] = 1
    image[_HOT] = 400
    images = {"sample": image, "ob": image}

    def outcome(name, **factor):
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        (tmp_path / name).mkdir()
        try:
            result = run(tmp_path / name, images, rebin_by_tof=True, **factor, **options)
        finally:
            logger.remove(sink)
        return result, messages

    (without, expected), (with_one, messages) = outcome("none"), outcome("one", rebin_by_spatial=factor)

    assert sc.identical(with_one, without, equal_nan=True)
    assert messages == expected


def _counts(masks):
    values = np.arange(1.0, 17.0).reshape(4, 4)
    data = sc.DataArray(sc.array(dims=["y", "x"], values=values, variances=values, unit="counts"))
    for name, pixels in masks.items():
        mask = np.zeros((4, 4), dtype=bool)
        for pixel in pixels:
            mask[pixel] = True
        data.masks[name] = sc.array(dims=["y", "x"], values=mask)
    return data


def test_rebin_spatial_names_the_masks_that_leave_a_block_without_a_good_pixel():
    top_left = [(0, 0), (0, 1), (1, 0), (1, 1)]
    dead = [*top_left[:2], (2, 2)]
    hot = top_left[2:]
    result = rebin_spatial(_counts({"dead": dead, "hot": hot, "unused": [(3, 3)]}), 2)

    np.testing.assert_array_equal(result.values, [[0, 22], [46, 54 - 11 - 16]])
    np.testing.assert_array_equal(result.variances, result.values)
    np.testing.assert_array_equal(result.masks["dead"].values, [[True, False], [False, False]])
    np.testing.assert_array_equal(result.masks["hot"].values, [[True, False], [False, False]])
    assert not result.masks["unused"].values.any()


def test_rebin_spatial_combines_masks_of_different_dimensions():
    data = sc.concat([_counts({}), _counts({})], "tof")
    data.masks["row"] = sc.array(dims=["y"], values=[True, False, False, False])
    per_frame = np.zeros((2, 4, 4), dtype=bool)
    per_frame[1, 1, :2] = True
    data.masks["per_frame"] = sc.array(dims=["tof", "y", "x"], values=per_frame)
    data.masks["frame"] = sc.array(dims=["tof"], values=[False, True])

    result = rebin_spatial(data, 2)

    np.testing.assert_array_equal(result.values[:, 0], [[11, 15], [0, 15]])
    expected = np.zeros((2, 2, 2), dtype=bool)
    expected[1, 0, 0] = True
    for name in ("row", "per_frame"):
        np.testing.assert_array_equal(result.masks[name].transpose(["tof", "y", "x"]).values, expected)
    np.testing.assert_array_equal(result.masks["frame"].values, [False, True])
