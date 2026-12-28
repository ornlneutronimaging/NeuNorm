"""``background_roi``: both means cover the same good pixels, whichever side carries the mask."""

import h5py
import numpy as np
import pytest
import scipp as sc
from PIL import Image

from neunorm.data_models.roi import MaskROI
from neunorm.pipelines.mars_ccd import run_mars_ccd_pipeline
from neunorm.pipelines.mars_tpx3 import run_mars_tpx3_pipeline
from neunorm.pipelines.venus_ccd import run_venus_ccd_pipeline
from neunorm.processing import normalizer
from neunorm.processing.normalizer import normalize_transmission, normalize_with_dark
from neunorm.processing.spectrum_reducer import normalize_roi_spectrum

_SIZE = 24
_OPEN = 40
_BACKGROUND = (0, 0, 10, 10)  # 100 pixels, free of sample
_SAMPLE = np.s_[14:, 14:]  # covered by a sample of transmission 0.5
_DARK = 8

_DEAD = [(2, 1), (2, 5), (4, 7), (6, 3), (8, 8)]
_BRIGHT = (5, 5)


def _scene(factors):
    """Sample and open-beam counts with the same bad pixels, as ``(y, x)`` images."""
    ob = np.full((_SIZE, _SIZE), _OPEN)
    sample = ob.copy()
    sample[_SAMPLE] //= 2
    for pixel, factor in factors.items():
        ob[pixel] *= factor
        sample[pixel] *= factor
    return sample, ob


def _write_tiff(path, counts):
    exif = Image.Exif()
    for tag, text in ((65025, "ManufacturerStr:DW936_BV"), (65026, "ExposureTime:30.0"), (65027, "MotSlitVB.RBV:42.0")):
        exif[tag] = text
    Image.fromarray(counts.astype(np.float32)).save(path, exif=exif)
    return path


def _write_events(path, counts):
    event_id = np.repeat(np.arange(_SIZE * _SIZE), counts.ravel()).astype(np.int32)
    with h5py.File(path, "w") as file:
        bank = file.create_group("entry/bank1_events")
        bank.create_dataset("event_id", data=event_id)
        bank.create_dataset("event_time_offset", data=np.zeros(event_id.size, dtype=np.int64))
    return path


def _run_ccd(pipeline, tmp_path, sample, ob, *, dark):
    paths = {"sample": sample, "ob": ob, "dark": np.zeros_like(ob)}
    if dark:
        paths = {name: counts + _DARK for name, counts in paths.items()}
    files = {name: _write_tiff(tmp_path / f"{name}.tiff", counts) for name, counts in paths.items()}
    return pipeline(
        [[files["sample"]]],
        [[files["ob"]]],
        dark_paths=[[files["dark"]]] if dark else None,
        output_path=tmp_path / "out.hdf5",
        background_roi=_BACKGROUND,
    )


def _transmission_behind_the_sample(result):
    return result.transpose(["N_image", "y", "x"]).values[0][_SAMPLE]


@pytest.mark.parametrize("pipeline", [run_mars_ccd_pipeline, run_venus_ccd_pipeline])
def test_ccd_dead_pixels_leave_both_background_means(tmp_path, pipeline):
    """5 dead of 100 pixels would give 0.475 where the transmission is 0.5."""
    result = _run_ccd(pipeline, tmp_path, *_scene(dict.fromkeys(_DEAD, 0)), dark=False)

    np.testing.assert_allclose(_transmission_behind_the_sample(result), 0.5, rtol=1e-6)


@pytest.mark.parametrize("pipeline", [run_mars_ccd_pipeline, run_venus_ccd_pipeline])
def test_ccd_dead_pixels_leave_both_background_means_with_a_dark_frame(tmp_path, pipeline):
    """A dead pixel reads zero in every frame, below the dark level of its neighbours."""
    sample, ob = _scene({})
    for pixel in _DEAD:
        sample[pixel] = ob[pixel] = -_DARK

    result = _run_ccd(pipeline, tmp_path, sample, ob, dark=True)

    np.testing.assert_allclose(_transmission_behind_the_sample(result), 0.5, rtol=1e-6)


@pytest.mark.parametrize(
    "factors",
    [
        pytest.param(dict.fromkeys(_DEAD, 0), id="5-dead"),
        pytest.param({_BRIGHT: 10}, id="10-times-too-bright"),
        pytest.param({_BRIGHT: 100}, id="100-times-too-bright"),
    ],
)
def test_mars_tpx3_bad_pixels_leave_both_background_means(tmp_path, factors):
    """The three cases would give 0.475, 0.545 and 0.995 where the transmission is 0.5."""
    sample, ob = _scene(factors)
    result = run_mars_tpx3_pipeline(
        [[_write_events(tmp_path / "sample.h5", sample)]],
        [[_write_events(tmp_path / "ob.h5", ob)]],
        output_path=tmp_path / "out.hdf5",
        detector_shape=(_SIZE, _SIZE),
        background_roi=_BACKGROUND,
    )

    np.testing.assert_allclose(_transmission_behind_the_sample(result), 0.5, rtol=1e-6)


def _counts(values, dims):
    return sc.DataArray(sc.array(dims=dims, values=values, variances=values.copy(), unit="counts"))


@pytest.mark.parametrize("masked_side", ["sample", "ob"])
def test_uncertainty_follows_the_shared_pixels(masked_side):
    sample = _counts(np.full((6, 6), 50.0), ["y", "x"])
    ob = _counts(np.full((6, 6), 100.0), ["y", "x"])
    ob.values[0, 0] = 900.0
    bad = np.zeros((6, 6), dtype=bool)
    bad[0, 0] = True
    {"sample": sample, "ob": ob}[masked_side].masks["bad"] = sc.array(dims=["y", "x"], values=bad)

    result = normalize_transmission(sample, ob, background_roi=(0, 0, 2, 2))

    # three good pixels in the region: Var(mean) / mean**2 = 1 / (3 * mean)
    expected = 1 / 50 + 1 / 100 + 1 / (3 * 50) + 1 / (3 * 100)
    np.testing.assert_allclose(result.values[5, 5], 1.0)
    np.testing.assert_allclose(result.variances[5, 5], expected)


@pytest.mark.parametrize("dark_level", [None, 10.0])
def test_a_mask_per_image_selects_the_open_beam_pixels_per_image(dark_level):
    """A 3D sample mask with a 2D open beam gives one open-beam mean per image."""
    offset = dark_level or 0.0
    sample = _counts(np.full((2, 6, 6), 50.0) + offset, ["N_image", "y", "x"])
    ob_values = np.full((6, 6), 100.0)
    ob_values[0, 0] = 900.0
    ob = _counts(ob_values + offset, ["y", "x"])
    bad = np.zeros((2, 6, 6), dtype=bool)
    bad[0, 0, 0] = True
    sample.masks["bad"] = sc.array(dims=["N_image", "y", "x"], values=bad)

    if dark_level is None:
        result = normalize_transmission(sample, ob, background_roi=(0, 0, 2, 2))
    else:
        dark = _counts(np.full((6, 6), dark_level), ["y", "x"])
        result = normalize_with_dark(sample, ob, dark, background_roi=(0, 0, 2, 2))

    # image 0 leaves the bright pixel out of both means, image 1 has it in the open beam: mean 300
    np.testing.assert_allclose(result.values[:, 5, 5], [1.0, 3.0])
    assert result.dims == sample.dims
    assert np.all(result.variances > 0)


def _two_images(ob_dims, *, second_is_missing):
    """Two images of 50 counts; the background region of the second has no good pixel."""
    sample = _counts(np.full((2, 6, 6), 50.0), ["N_image", "y", "x"])
    ob = _counts(np.full((2, 6, 6) if "N_image" in ob_dims else (6, 6), 100.0), ob_dims)
    empty = np.zeros((2, 6, 6), dtype=bool)
    empty[1, :3, :3] = True
    sample.masks["bad"] = sc.array(dims=["N_image", "y", "x"], values=empty)
    if second_is_missing:
        sample.masks["missing"] = sc.array(dims=["N_image"], values=[False, True])
    return sample, ob


@pytest.mark.parametrize("dark_level", [None, 5.0])
@pytest.mark.parametrize("ob_dims", [["y", "x"], ["N_image", "y", "x"]], ids=["one-open-beam", "open-beam-per-image"])
def test_a_missing_image_may_have_an_empty_background(ob_dims, dark_level):
    """An empty region is refused in a valid image and ignored in a missing one."""

    def run(second_is_missing):
        sample, ob = _two_images(ob_dims, second_is_missing=second_is_missing)
        if dark_level is None:
            return normalize_transmission(sample, ob, background_roi=(1, 1, 3, 3))
        dark = _counts(np.full((6, 6), dark_level), ["y", "x"])
        return normalize_with_dark(sample, ob, dark, background_roi=(1, 1, 3, 3))

    with pytest.raises(ValueError, match="must be strictly positive"):
        run(second_is_missing=False)

    result = run(second_is_missing=True)
    np.testing.assert_allclose(result.values[0], 1.0)
    assert np.all(result.variances[0] > 0)
    np.testing.assert_array_equal(result.masks["missing"].values, [False, True])


def test_only_the_regions_are_repeated_per_image(monkeypatch):
    """The open beam is cut to the regions before it is repeated, and the regions keep their place."""
    repeated = []
    concat = sc.concat
    monkeypatch.setattr(normalizer.sc, "concat", lambda x, dim: repeated.extend(x) or concat(x, dim))
    sample = _counts(np.full((3, 40, 40), 50.0), ["N_image", "y", "x"])
    ob_values = np.full((40, 40), 900.0)
    ob_values[20:24, 30:32] = 100.0
    ob = _counts(ob_values, ["y", "x"])
    bad = np.zeros((3, 40, 40), dtype=bool)
    bad[1, 20, 30] = True
    sample.masks["bad"] = sc.array(dims=["N_image", "y", "x"], values=bad)
    selection = np.zeros((40, 40), dtype=bool)
    selection[22:24, 30:32] = True

    result = normalize_transmission(sample, ob, background_roi=[(30, 20, 32, 22), MaskROI(selection=selection)])

    assert {(array.sizes["y"], array.sizes["x"]) for array in repeated} == {(4, 2)}
    np.testing.assert_allclose(result.values[:, 0, 0], 100.0 / 900.0)


def test_a_pixel_mask_that_the_sample_cannot_share_is_refused():
    """Two open-beam images masked differently have no common mean with one sample image."""
    sample = sc.DataArray(sc.array(dims=["y", "x"], values=[[50.0, 100.0, 200.0]], unit="counts"))
    ob = sc.DataArray(sc.array(dims=["N_image", "y", "x"], values=[[[100.0, 100.0, 200.0]]] * 2, unit="counts"))
    ob.masks["bad"] = sc.array(dims=["N_image", "y", "x"], values=[[[False, False, True]], [[False] * 3]])

    with pytest.raises(ValueError, match="cannot symmetrize mask 'bad'"):
        normalize_transmission(sample, ob, background_roi=(1, 0, 3, 1))


@pytest.mark.parametrize("dark_level", [None, 5.0])
@pytest.mark.parametrize(
    ("flagged_side", "ob_dims"),
    [("sample", ["y", "x"]), ("sample", ["N_image", "y", "x"]), ("ob", ["N_image", "y", "x"])],
    ids=["sample-flag-one-open-beam", "sample-flag-open-beam-per-image", "open-beam-flag"],
)
def test_an_image_flag_and_a_pixel_mask_of_one_name_stay_apart(ob_dims, flagged_side, dark_level):
    """The flag of the second image must not turn into pixels, nor the pixel into a flag."""
    offset = dark_level or 0.0
    sample_values = np.full((2, 6, 6), 50.0)
    ob_values = np.full((2, 6, 6) if "N_image" in ob_dims else (6, 6), 100.0)
    {"sample": ob_values, "ob": sample_values}[flagged_side][..., 1, 1] = 9000.0
    sample = _counts(sample_values + offset, ["N_image", "y", "x"])
    ob = _counts(ob_values + offset, ob_dims)
    pixel = np.zeros((6, 6), dtype=bool)
    pixel[1, 1] = True
    flag, bad = sc.array(dims=["N_image"], values=[False, True]), sc.array(dims=["y", "x"], values=pixel)
    sample.masks["bad"], ob.masks["bad"] = (flag, bad) if flagged_side == "sample" else (bad, flag)

    if dark_level is None:
        result = normalize_transmission(sample, ob, background_roi=(1, 1, 3, 3))
    else:
        dark = _counts(np.full((6, 6), dark_level), ["y", "x"])
        result = normalize_with_dark(sample, ob, dark, background_roi=(1, 1, 3, 3))

    np.testing.assert_allclose(result.values[0, 4, 4], 1.0)
    expected = np.broadcast_to(pixel, (2, 6, 6)).copy()
    expected[1] = True
    np.testing.assert_array_equal(result.masks["bad"].transpose(["N_image", "y", "x"]).values, expected)


def test_a_spectrum_keeps_a_bin_flag_and_a_pixel_mask_of_one_name_apart():
    sample = _counts(np.full((2, 6, 6), 50.0), ["tof", "y", "x"])
    ob = _counts(np.full((2, 6, 6), 100.0), ["tof", "y", "x"])
    ob.values[:, 1, 1] = 9000.0
    pixel = np.zeros((6, 6), dtype=bool)
    pixel[1, 1] = True
    sample.masks["bad"] = sc.array(dims=["tof"], values=[False, True])
    ob.masks["bad"] = sc.array(dims=["y", "x"], values=pixel)

    spectrum = normalize_roi_spectrum(sample, ob, (1, 1, 3, 3))

    np.testing.assert_allclose(spectrum.values, 0.5)
    np.testing.assert_array_equal(spectrum.masks["bad"].values, [False, True])
