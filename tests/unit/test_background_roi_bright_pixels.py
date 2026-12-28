"""CCD ``background_roi``: pixels that the gamma filter replaced are left out of both means."""

import numpy as np
import pytest
import scipp as sc
from PIL import Image

from neunorm.filters.gamma_filter import apply_gamma_filter
from neunorm.pipelines.mars_ccd import run_mars_ccd_pipeline
from neunorm.pipelines.venus_ccd import run_venus_ccd_pipeline
from neunorm.processing.normalizer import _roi_dark_mean_covariance, normalize_transmission, normalize_with_dark

_SIZE = 24
_OPEN = 40
_BACKGROUND = (0, 0, 10, 10)  # 100 pixels, free of sample
_SAMPLE = np.s_[14:, 14:]  # covered by a sample of transmission 0.5
_PIXEL = (5, 5)
_DARK = 8

_PIPELINES = pytest.mark.parametrize("pipeline", [run_mars_ccd_pipeline, run_venus_ccd_pipeline])


def _write(path, counts):
    exif = Image.Exif()
    exif[65025], exif[65026] = "ManufacturerStr:DW936_BV", "ExposureTime:30.0"
    Image.fromarray(counts.astype(np.float32)).save(path, exif=exif)
    return path


def _scene():
    """Two sample images and one open-beam image, without noise."""
    ob = np.full((1, _SIZE, _SIZE), float(_OPEN))
    sample = np.repeat(ob, 2, axis=0)
    sample[:, *_SAMPLE] /= 2
    return sample, ob


def _run(pipeline, tmp_path, sample, ob, dark=None, **options):
    files = {}
    for name, stack in (("sample", sample), ("ob", ob), ("dark", dark)):
        if stack is not None:
            files[name] = [_write(tmp_path / f"{name}_{i}.tiff", image) for i, image in enumerate(stack)]
    options = {"background_roi": _BACKGROUND, **options}
    dark_paths = None if dark is None else [files["dark"]]
    return pipeline([files["sample"]], [files["ob"]], dark_paths, output_path=tmp_path / "out.hdf5", **options)


@_PIPELINES
@pytest.mark.parametrize("dark_level", [None, _DARK])
@pytest.mark.parametrize("brightness", [3, 10, 100])
def test_a_pixel_too_bright_in_every_frame_leaves_both_means(tmp_path, pipeline, brightness, dark_level):
    """The result would be 0.51, 0.545 and 0.995 where the transmission is 0.5."""
    sample, ob = _scene()
    sample[:, *_PIXEL] *= brightness
    ob[:, *_PIXEL] *= brightness
    dark = None
    if dark_level is not None:
        sample, ob, dark = sample + dark_level, ob + dark_level, np.full_like(ob, dark_level)

    result = _run(pipeline, tmp_path, sample, ob, dark)

    np.testing.assert_allclose(result.values[:, *_SAMPLE], 0.5, rtol=1e-6)
    assert list(result.masks) == ["dead_pixels"]
    assert not result.masks["dead_pixels"].values.any()


@_PIPELINES
def test_a_pixel_with_a_high_dark_current_leaves_both_means(tmp_path, pipeline):
    """The filter replaces it before the dark frame is subtracted, which would leave no counts there."""
    sample, ob = _scene()
    dark = np.full_like(ob, _DARK)
    dark[:, *_PIXEL] = 4000.0

    result = _run(pipeline, tmp_path, sample + dark, ob + dark, dark)

    np.testing.assert_allclose(result.values[:, *_SAMPLE], 0.5, rtol=1e-6)


@_PIPELINES
def test_a_gamma_spike_leaves_the_means_of_its_own_image(tmp_path, pipeline):
    """The spike hits a pixel of half the sensitivity, whose neighbours are no measure of it."""
    sample, ob = _scene()
    sample[:, *_PIXEL] /= 2
    ob[:, *_PIXEL] /= 2
    (tmp_path / "clean").mkdir()
    clean = _run(pipeline, tmp_path / "clean", sample, ob)
    sample[1, *_PIXEL] = 9000.0

    result = _run(pipeline, tmp_path, sample, ob)

    np.testing.assert_allclose(result.values[:, *_SAMPLE], 0.5, rtol=1e-6)
    np.testing.assert_allclose(result.values[0], clean.values[0], rtol=1e-6)


@_PIPELINES
def test_only_the_scale_of_noisy_clean_data_depends_on_the_replaced_pixels(tmp_path, pipeline):
    """The image and its masks are those of the filtered sample; each image has one factor."""
    rng = np.random.default_rng(3)
    sample, ob = (rng.poisson(10 * stack).astype(np.float32) for stack in _scene())
    data = sc.DataArray(sc.array(dims=["N_image", "y", "x"], values=sample, variances=sample))
    filtered, replaced = apply_gamma_filter(data, return_replaced=True)
    x0, y0, x1, y1 = _BACKGROUND
    region = np.s_[y0:y1, x0:x1]
    kept = ~replaced.values[:, *region]
    assert not kept.all()

    result = _run(pipeline, tmp_path, sample, ob)

    for i in range(2):
        factor = ob[0][region][kept[i]].mean(dtype=float) / filtered.values[i][region][kept[i]].mean(dtype=float)
        np.testing.assert_allclose(result.values[i], filtered.values[i] / ob[0] * factor, rtol=1e-5)
    assert list(result.masks) == ["dead_pixels"]
    assert not result.masks["dead_pixels"].values.any()


@_PIPELINES
def test_a_region_that_the_filter_emptied_stops_the_run(tmp_path, pipeline):
    sample, ob = _scene()
    sample[1, *_PIXEL] = 9000.0

    with pytest.raises(ValueError, match="gamma filter replaced do not count; choose a larger region"):
        _run(pipeline, tmp_path, sample, ob, background_roi=(5, 5, 6, 6))


def _counts(values, dims):
    return sc.DataArray(sc.array(dims=dims, values=values, variances=values.copy(), unit="counts"))


@pytest.mark.parametrize("dark_level", [0.0, 10.0])
def test_the_uncertainty_follows_the_pixels_left_in_each_image(dark_level):
    """Three pixels are left in the first image and four in the second."""
    sample = _counts(np.full((2, 6, 6), 50.0 + dark_level), ["N_image", "y", "x"])
    ob = _counts(np.full((6, 6), 100.0 + dark_level), ["y", "x"])
    exclude = np.zeros((2, 6, 6), dtype=bool)
    exclude[0, 0, 0] = True
    options = {
        "background_roi": (0, 0, 2, 2),
        "background_exclude": sc.array(dims=["N_image", "y", "x"], values=exclude),
    }

    if dark_level:
        result = normalize_with_dark(sample, ob, _counts(np.full((6, 6), dark_level), ["y", "x"]), **options)
    else:
        result = normalize_transmission(sample, ob, **options)

    # Each image counts signal and dark. The subtracted dark frame is shared: its net weight is 1/s - 1/o.
    pixel = (50 + dark_level) / 50**2 + (100 + dark_level) / 100**2 + dark_level * (1 / 50 - 1 / 100) ** 2
    np.testing.assert_allclose(result.values, 1.0)
    np.testing.assert_allclose(result.variances[:, 5, 5], [pixel * (1 + 1 / 3), pixel * (1 + 1 / 4)])


def test_an_emptied_region_is_nan_without_the_strict_check():
    sample = _counts(np.full((2, 6, 6), 50.0), ["N_image", "y", "x"])
    ob = _counts(np.full((6, 6), 100.0), ["y", "x"])
    exclude = np.zeros((2, 6, 6), dtype=bool)
    exclude[1, 0, 0] = True

    result = normalize_transmission(
        sample,
        ob,
        background_roi=(0, 0, 1, 1),
        background_roi_strict=False,
        background_exclude=sc.array(dims=["N_image", "y", "x"], values=exclude),
    )

    np.testing.assert_allclose(result.values[0], 1.0)
    assert np.isnan(result.values[1]).all()


@pytest.mark.parametrize(
    "exclude",
    [
        sc.zeros(dims=["y", "x"], shape=[6, 6]),
        sc.zeros(dims=["y", "x"], shape=[5, 6], dtype=bool),
        sc.zeros(dims=["N_image"], shape=[2], dtype=bool),
    ],
    ids=["numbers", "size", "dims"],
)
def test_pixels_to_exclude_must_fit_the_sample(exclude):
    sample = _counts(np.full((2, 6, 6), 50.0), ["N_image", "y", "x"])
    ob = _counts(np.full((6, 6), 100.0), ["y", "x"])

    with pytest.raises(ValueError, match="background_exclude must be boolean and fit the sample"):
        normalize_transmission(sample, ob, background_roi=(0, 0, 2, 2), background_exclude=exclude)


def test_the_gamma_filter_reports_the_replaced_pixels_on_request():
    values = np.full((2, 6, 6), 50.0)
    values[1, 2, 3] = 9000.0
    data = _counts(values, ["N_image", "y", "x"])

    plain = apply_gamma_filter(data)
    filtered, replaced = apply_gamma_filter(data, return_replaced=True)

    assert sc.identical(filtered, plain)
    assert replaced.dims == data.dims
    np.testing.assert_array_equal(replaced.values, values > 1000)


@pytest.mark.parametrize("ob_dims", [["y", "x"], ["N_image", "y", "x"]], ids=["one-open-beam", "open-beam-per-image"])
@pytest.mark.parametrize("per_image", [False, True], ids=["mask", "mask-and-exclusion-per-image"])
def test_a_masked_nan_of_the_dark_frame_leaves_the_uncertainty_alone(ob_dims, per_image):
    """Two good pixels are left in the region; an uncorrected shared dark frame would give 0.060."""
    dark_values = np.full((6, 6), 10.0)
    dark_values[0, 2] = np.nan
    dark = _counts(dark_values, ["y", "x"])
    sample = _counts(np.full((2, 6, 6), 60.0), ["N_image", "y", "x"])
    ob = _counts(np.full((2, 6, 6) if "N_image" in ob_dims else (6, 6), 110.0), ob_dims)
    bad = np.isnan(dark_values)
    sample.masks["bad"] = sc.array(dims=["y", "x"], values=bad)
    exclude = sc.array(dims=["N_image", "y", "x"], values=np.stack([bad, bad])) if per_image else None

    result = normalize_with_dark(sample, ob, dark, background_roi=(0, 0, 3, 1), background_exclude=exclude)

    np.testing.assert_allclose(result.values[:, 5, 5], 1.0)
    np.testing.assert_allclose(result.variances[:, 5, 5], 0.054)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_the_dark_covariance_drops_only_the_excluded_pixels(value):
    """The pixel is left out in the first image and stays in the second, where its variance must count."""
    dark = sc.DataArray(
        sc.array(dims=["y", "x"], values=np.ones((1, 3)), variances=[[10, 10, value]], unit="counts", dtype="float32")
    )
    stack = _counts(np.full((2, 1, 3), 50.0), ["N_image", "y", "x"]).astype("float32")
    stack.masks["bad"] = sc.array(dims=["N_image", "y", "x"], values=[[[False, False, True]], [[False] * 3]])
    flat = stack["N_image", 0].copy()

    covariance = _roi_dark_mean_covariance(stack, stack, dark, [(0, 0, 3, 1)])
    reference = _roi_dark_mean_covariance(flat, flat, dark, [(0, 0, 3, 1)])

    np.testing.assert_allclose(covariance.values, [20 / 4, value])
    assert covariance.unit == reference.unit
    assert covariance.dtype == reference.dtype
