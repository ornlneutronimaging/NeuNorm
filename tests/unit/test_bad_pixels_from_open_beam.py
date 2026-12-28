"""TPX3: dead and hot pixels are read from the open beam, so a sample cannot pass for bad pixels."""

import h5py
import numpy as np
import pytest
from PIL import Image
from test_progress_pipelines import _venus_metadata_nexus

from neunorm.pipelines.mars_tpx3 import run_mars_tpx3_pipeline
from neunorm.pipelines.venus_tpx3_histogram import run_venus_tpx3_histogram_pipeline

_SIZE = 40
_COUNTS = 400
_COVERED = np.s_[:, :28]  # the sample covers 70% of the field
_OPEN = np.s_[:, 28:]
_BACKGROUND = (30, 0, 40, 40)
_HOT = (10, 5)
_DEAD = (20, 7)


def _scene(transmission):
    """Poisson counts for a sample over 70% of the field, with one hot and one dead pixel behind it."""
    rng = np.random.default_rng(20)
    expected = np.full((_SIZE, _SIZE), float(_COUNTS))
    ob = rng.poisson(expected)
    expected[_COVERED] *= transmission
    sample = rng.poisson(expected)
    for image in (sample, ob):
        image[_HOT] = 3 * _COUNTS
        image[_DEAD] = 0
    return sample, ob


def _only(pixel):
    mask = np.zeros((_SIZE, _SIZE), dtype=bool)
    mask[pixel] = True
    return mask


def _run_mars(tmp_path, sample, ob, **options):
    paths = {}
    for family, counts in (("sample", sample), ("ob", ob)):
        paths[family] = tmp_path / f"{family}.h5"
        event_id = np.repeat(np.arange(_SIZE * _SIZE), counts.ravel()).astype(np.int32)
        with h5py.File(paths[family], "w") as file:
            bank = file.create_group("entry/bank1_events")
            bank.create_dataset("event_id", data=event_id)
            bank.create_dataset("event_time_offset", data=np.zeros(event_id.size, dtype=np.int64))
    result = run_mars_tpx3_pipeline(
        [[paths["sample"]]],
        [[paths["ob"]]],
        output_path=tmp_path / "out.hdf5",
        detector_shape=(_SIZE, _SIZE),
        **options,
    )
    return result.transpose(["N_image", "y", "x"])


@pytest.mark.parametrize("transmission", [0.3, 0.6])
def test_mars_tpx3_open_area_beside_a_large_sample_is_not_hot(tmp_path, transmission):
    """With 0.3 all of the open area would be masked, with 0.6 about half of it."""
    result = _run_mars(tmp_path, *_scene(transmission))

    np.testing.assert_array_equal(result.masks["hot_pixels"].transpose(["y", "x"]).values, _only(_HOT))
    np.testing.assert_array_equal(result.masks["dead_pixels"].transpose(["y", "x"]).values, _only(_DEAD))


@pytest.mark.parametrize("transmission", [0.3, 0.6])
def test_mars_tpx3_background_roi_beside_a_large_sample(tmp_path, transmission):
    """With 0.3 the run would stop for want of counts, with 0.6 the result would be 0.63."""
    result = _run_mars(tmp_path, *_scene(transmission), background_roi=_BACKGROUND)

    good = ~(_only(_HOT) | _only(_DEAD))[_COVERED]
    mean = result.values[0][_COVERED][good].mean()
    np.testing.assert_allclose(mean, transmission, rtol=0.01)


@pytest.mark.parametrize("factor", [0, 10])
def test_mars_tpx3_bad_pixel_inside_the_background_roi(tmp_path, factor):
    """A pixel found in the open beam leaves both means, beside a sample over most of the field."""
    sample, ob = _scene(0.6)
    for y in range(5):
        sample[y, 32] *= factor
        ob[y, 32] *= factor
    result = _run_mars(tmp_path, sample, ob, background_roi=(30, 0, 40, 10))

    good = ~(_only(_HOT) | _only(_DEAD))[_COVERED]
    np.testing.assert_allclose(result.values[0][_COVERED][good].mean(), 0.6, rtol=0.01)


def test_mars_tpx3_opaque_sample_is_not_dead(tmp_path):
    result = _run_mars(tmp_path, *_scene(0.0))

    np.testing.assert_array_equal(result.masks["dead_pixels"].transpose(["y", "x"]).values, _only(_DEAD))
    assert result.values[0, 0, 0] == 0.0


def test_venus_tpx3_histogram_open_area_is_not_hot_after_a_spatial_rebin(tmp_path):
    """Two frames that share the counts of the scene, rebinned by 2."""
    kwargs = {}
    for family, counts in zip(("sample", "ob"), _scene(0.3)):
        tiffs = []
        for i, frame in enumerate((counts // 2, counts - counts // 2)):
            tiffs.append(tmp_path / f"{family}_{i}.tiff")
            Image.fromarray(frame.astype(np.float32)).save(tiffs[-1])
        kwargs[f"{family}_tiff_paths"] = [tiffs]
        kwargs[f"{family}_hdf5_paths"] = [_venus_metadata_nexus(tmp_path / f"{family}.nxs.h5", 1000, tof_bins=2)]

    result = run_venus_tpx3_histogram_pipeline(output_path=tmp_path / "out.hdf5", rebin_by_spatial=2, **kwargs)

    open_blocks = np.s_[:, 14:]
    assert not result.masks["hot_pixels"].values[open_blocks].any()
    np.testing.assert_allclose(result.values[:, :, 14:].mean(), 1.0, rtol=0.01)
