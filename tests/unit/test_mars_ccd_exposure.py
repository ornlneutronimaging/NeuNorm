"""MARS CCD: the exposure times of sample and open beam must agree, because nothing corrects for them."""

import numpy as np
import pytest
from astropy.io import fits
from loguru import logger
from PIL import Image

from neunorm.pipelines.mars_ccd import run_mars_ccd_pipeline

_RATE = 20.0  # open-beam counts per second
_TRANSMISSION = 0.5
_BACKGROUND = (0, 0, 16, 4)


def _write(path, counts, recorded):
    exif = Image.Exif()
    if recorded is not None:
        exif[65027] = f"ExposureTime:{recorded}"
    exif[65025] = "ManufacturerStr:DW936_BV"
    for tag, name in ((65052, "MotSlitVB"), (65054, "MotSlitVT"), (65056, "MotSlitHR"), (65058, "MotSlitHL")):
        exif[tag] = f"{name}.RBV:42.0"
    Image.fromarray(counts.astype(np.float32)).save(path, exif=exif)
    return path


def _sample_counts(exposure):
    counts = np.full((16, 16), _RATE * exposure * _TRANSMISSION)
    counts[:4] = _RATE * exposure  # the background region, free of sample
    return counts


def _run(tmp_path, sample_runs, ob_runs, *, tags=True, **options):
    """Run the pipeline on one run per list of exposure times, with one image per time.

    A text in place of a time is what the file records for an image of 30 s.
    """
    paths = {}
    for family, runs in (("sample", sample_runs), ("ob", ob_runs)):
        paths[family] = []
        for i, run in enumerate(runs):
            files = []
            for j, recorded in enumerate(run):
                exposure = 30.0 if isinstance(recorded, str) else recorded
                counts = _sample_counts(exposure) if family == "sample" else np.full((16, 16), _RATE * exposure)
                files.append(_write(tmp_path / f"{family}_{i}_{j}.tiff", counts, recorded if tags else None))
            paths[family].append(files)
    return run_mars_ccd_pipeline(paths["sample"], paths["ob"], output_path=tmp_path / "out.hdf5", **options)


@pytest.fixture
def warnings():
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(sink)


def test_different_exposures_stop_the_run_and_name_both_times(tmp_path):
    """30 s against 60 s would give 0.25 where the transmission is 0.5."""
    with pytest.raises(ValueError, match="exposure") as error:
        _run(tmp_path, [[30.0, 30.0]], [[60.0, 60.0]])

    message = str(error.value)
    assert "sample 30," in message
    assert "open beam 60" in message
    assert "background_roi" in message
    assert "metadata_match_atol" in message
    assert not (tmp_path / "out.hdf5").exists()


def test_one_open_beam_image_of_another_exposure_stops_the_run(tmp_path):
    with pytest.raises(ValueError, match="open beam 30 to 60"):
        _run(tmp_path, [[30.0, 30.0]], [[30.0, 60.0]])


def test_background_roi_cancels_the_exposure_and_warns(tmp_path, warnings):
    transmission = _run(tmp_path, [[30.0, 30.0]], [[60.0, 60.0]], background_roi=_BACKGROUND)

    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=1e-6)
    assert any("sample 30," in message and "open beam 60" in message for message in warnings)


def test_the_tolerance_between_runs_applies_to_the_open_beam(tmp_path):
    with pytest.raises(ValueError, match="exposure"):
        _run(tmp_path, [[30.0]], [[30.05]], metadata_match_atol=0.01)

    transmission = _run(tmp_path, [[30.0]], [[30.05]], metadata_match_atol=0.1)
    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=2e-3)


def test_exposures_averaged_over_runs_are_compared_up_to_rounding(tmp_path, warnings):
    """The mean of three times 0.1 is not 0.1 in floating point."""
    with pytest.raises(ValueError, match="open beam 0.2"):
        _run(tmp_path, [[0.1]] * 3, [[0.2]])

    transmission = _run(tmp_path, [[0.1]] * 3, [[0.1]])
    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=1e-6)
    assert not warnings


def test_a_missing_exposure_time_is_reported(tmp_path, warnings):
    transmission = _run(tmp_path, [[30.0]], [[60.0, 60.0]], tags=False)

    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION / 2, rtol=1e-6)
    assert any("1 of 1 sample images and 2 of 2 open beam images" in message for message in warnings)


@pytest.mark.parametrize(
    ("sample", "ob", "tags", "missing"),
    [
        ([30.0, "nan"], [30.0], True, "1 of 2 sample images."),
        ([30.0, "nan"], [60.0, "nan"], True, "1 of 2 sample images and 1 of 2 open beam images."),
        ([30.0], [60.0], False, "1 of 1 sample images and 1 of 1 open beam images."),
    ],
    ids=["equal", "different", "none"],
)
def test_missing_times_are_counted_with_a_background_roi_too(tmp_path, warnings, sample, ob, tags, missing):
    transmission = _run(tmp_path, [sample], [ob], tags=tags, background_roi=_BACKGROUND)

    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=1e-6)
    assert any(missing in message for message in warnings)


@pytest.mark.parametrize("missing", ["nan", "", "unknown"])
def test_a_missing_time_does_not_hide_the_known_ones(tmp_path, missing):
    with pytest.raises(ValueError, match="sample 30 to 60, open beam 30"):
        _run(tmp_path, [[30.0, 60.0, missing]], [[30.0]])


@pytest.mark.parametrize("missing", ["nan", "", "unknown"])
@pytest.mark.parametrize("family", ["sample", "open beam"])
def test_a_missing_time_beside_equal_ones_is_a_warning(tmp_path, warnings, family, missing):
    runs = {"sample": [[30.0, 30.0]], "open beam": [[30.0, 30.0]]}
    runs[family] = [[30.0, missing]]
    transmission = _run(tmp_path, *runs.values())

    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=1e-6)
    assert [message.strip() for message in warnings if f"1 of 2 {family} images" in message]


@pytest.mark.parametrize("missing", ["nan", "", "unknown"])
def test_several_runs_without_a_readable_time_reach_the_warning(tmp_path, warnings, missing):
    transmission = _run(tmp_path, [[missing], [missing]], [[30.0], [30.0]])

    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=1e-6)
    assert np.isnan(transmission.coords["ExposureTime"].values).all()
    assert any("No exposure time could be read for 2 of 2 sample images." in message for message in warnings)


def test_a_time_known_in_one_of_several_runs_is_compared(tmp_path, warnings):
    transmission = _run(tmp_path, [[30.0, 30.0], ["unknown", 30.0]], [[30.0], ["unknown"]])

    np.testing.assert_allclose(transmission.values[:, 4:], _TRANSMISSION, rtol=1e-6)
    np.testing.assert_allclose(transmission.coords["ExposureTime"].values, [30.0, 30.0])
    assert any("1 of 4 sample images and 1 of 2 open beam images." in message for message in warnings)

    with pytest.raises(ValueError, match="sample 30, open beam 60"):
        _run(tmp_path, [[30.0], ["unknown"]], [[60.0], [60.0]])


def test_known_times_that_differ_between_runs_stop_beside_a_missing_one(tmp_path):
    with pytest.raises(ValueError, match="'ExposureTime' of image 0 does not match between the sample runs"):
        _run(tmp_path, [["unknown"], [30.0], [60.0]], [[30.0]])


@pytest.mark.parametrize("times", [[30.0, 29.0, 31.0], [29.0, 30.0, 31.0]], ids=["middle-first", "smallest-first"])
def test_the_order_of_the_runs_does_not_matter_beside_a_missing_time(tmp_path, times):
    """29 and 31 differ by more than the tolerance, although both are within it of 30."""
    with pytest.raises(ValueError, match="does not match between the sample runs"):
        _run(tmp_path, [*([time] for time in times), ["unknown"]], [[30.0]], metadata_match_atol=1.0)


def test_known_times_at_the_tolerance_pass_beside_a_missing_one(tmp_path):
    transmission = _run(tmp_path, [[30.0], [31.0], ["unknown"]], [[30.0]], metadata_match_atol=1.0)

    np.testing.assert_allclose(transmission.coords["ExposureTime"].values, [30.5])


def test_dark_runs_without_a_readable_time_are_combined(tmp_path, warnings):
    dark = [[_write(tmp_path / f"dark_{i}.tiff", np.full((16, 16), 7.0), "unknown")] for i in range(2)]

    transmission = _run(tmp_path, [[30.0]], [[30.0]], dark_paths=dark)

    expected = (_RATE * 30 * _TRANSMISSION - 7) / (_RATE * 30 - 7)
    np.testing.assert_allclose(transmission.values[:, 4:], expected, rtol=1e-6)
    assert any("2 of 2 dark images have no readable exposure time" in message for message in warnings)


def test_background_roi_with_a_dark_frame_does_not_cancel_the_exposure(tmp_path, warnings):
    """A dark rate of 1 count per second and a 60 s dark frame leave 30 counts too few in the 30 s sample."""
    files = {}
    for name, exposure, signal in (
        ("sample", 30.0, _sample_counts(30.0)),
        ("ob", 60.0, np.full((16, 16), _RATE * 60)),
        ("dark", 60.0, np.zeros((16, 16))),
    ):
        files[name] = [[_write(tmp_path / f"{name}.tiff", signal + exposure, exposure)]]

    transmission = run_mars_ccd_pipeline(
        files["sample"], files["ob"], files["dark"], tmp_path / "out.hdf5", background_roi=_BACKGROUND
    )

    np.testing.assert_allclose(transmission.values[:, 4:], 270 / 570, rtol=1e-6)
    assert any("only without a dark frame" in message for message in warnings)


def test_fits_exposure_times_are_compared(tmp_path):
    """FITS stores its keywords in upper case."""
    paths = {}
    for family, exposure in (("sample", 30.0), ("ob", 60.0)):
        hdu = fits.PrimaryHDU(np.full((16, 16), _RATE * exposure, dtype=np.float32))
        hdu.header["HIERARCH ExposureTime"] = exposure
        paths[family] = tmp_path / f"{family}.fits"
        hdu.writeto(paths[family])

    with pytest.raises(ValueError, match="sample 30, open beam 60"):
        run_mars_ccd_pipeline([[paths["sample"]]], [[paths["ob"]]], output_path=tmp_path / "out.hdf5")
