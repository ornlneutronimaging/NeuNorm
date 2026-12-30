"""Hot pixels and gamma hits in the MARS and VENUS CCD pipelines."""

import numpy as np
import pytest
import scipp as sc
import tifffile

from neunorm.filters.gamma_filter import apply_gamma_filter
from neunorm.pipelines.mars_ccd import run_mars_ccd_pipeline
from neunorm.pipelines.venus_ccd import run_venus_ccd_pipeline
from neunorm.processing.normalizer import normalize_with_dark
from neunorm.processing.reference_preparer import prepare_open_beam

PIPELINES = {"mars": run_mars_ccd_pipeline, "venus": run_venus_ccd_pipeline}
SHAPE = (24, 24)
DARK, SAMPLE, OPEN_BEAM = 500, 5000, 10000
T = SAMPLE / OPEN_BEAM
SPOT = (10, 12)
TAGS = {
    65022: "RunNo:1",  # left out of the first frame of each family
    65025: "ManufacturerStr:ANDOR",
    65027: "ExposureTime:30.0",
    65029: "IntegratedPCharge:0.1",
    65052: "MotSlitVB.RBV:42.3",
    65054: "MotSlitVT.RBV:42.8",
    65056: "MotSlitHR.RBV:41.4",
    65058: "MotSlitHL.RBV:42.4",
}

both_pipelines = pytest.mark.parametrize("pipeline", PIPELINES)


def _frames(level, n, hot=0):
    frames = np.full((n, *SHAPE), DARK + level, dtype=np.uint16)
    frames[:, *SPOT] += hot
    return frames


def _run(pipeline, tmp_path, sample, ob, dark=None, one_run_per_frame=False, **kwargs):
    paths = {}
    for family, frames in (("sample", sample), ("ob", ob), ("dark", dark)):
        paths[family] = []
        for i, frame in enumerate(() if frames is None else frames):
            paths[family].append(tmp_path / f"{family}_{i}.tiff")
            tags = [(tag, "s", 0, text, True) for tag, text in TAGS.items() if tag != 65022 or i]
            tifffile.imwrite(paths[family][-1], frame, extratags=tags, metadata=None)
    runs = {name: [[p] for p in group] if one_run_per_frame else [group] for name, group in paths.items()}
    return PIPELINES[pipeline](
        [paths["sample"]], runs["ob"], runs["dark"] if dark is not None else None, tmp_path / "t.h5", **kwargs
    )


@both_pipelines
@pytest.mark.parametrize("background_roi", [None, (8, 8, 16, 16)])
def test_hot_pixel_is_corrected(pipeline, background_roi, tmp_path):
    """A pixel that is hot in sample, dark and open beam gets the transmission of its surroundings."""
    result = _run(
        pipeline,
        tmp_path,
        _frames(SAMPLE, 1, hot=12000),
        _frames(OPEN_BEAM, 3, hot=12000),
        _frames(0, 2, hot=12000),
        background_roi=background_roi,
    )
    np.testing.assert_allclose(result.values, T if background_roi is None else 1.0, rtol=1e-5)


@both_pipelines
@pytest.mark.parametrize("with_dark", [True, False])
def test_gamma_hit_in_sample_is_replaced(pipeline, with_dark, tmp_path):
    """A gamma hit in the sample is replaced with or without a dark image."""
    sample = _frames(SAMPLE, 2)
    sample[0, *SPOT] = 60000
    result = _run(pipeline, tmp_path, sample, _frames(OPEN_BEAM, 3), _frames(0, 2) if with_dark else None)
    expected = T if with_dark else (SAMPLE + DARK) / (OPEN_BEAM + DARK)
    np.testing.assert_allclose(result.values, expected, rtol=1e-5)


@both_pipelines
@pytest.mark.parametrize("n_ob", [3, 4, 7])
def test_gamma_track_in_one_open_beam_drops_out(pipeline, n_ob, tmp_path):
    """The median keeps a gamma track in one of three or more open beams out of the result."""
    ob = _frames(OPEN_BEAM, n_ob)
    ob[1, 5, 3:20] = 60000
    result = _run(pipeline, tmp_path, _frames(SAMPLE, 1), ob, _frames(0, 2))
    np.testing.assert_allclose(result.values, T, rtol=1e-5)


@both_pipelines
def test_seven_open_beam_runs_of_one_frame_equal_one_run_of_seven(pipeline, tmp_path):
    """Open beams given as seven runs of one frame count as seven frames, so a gamma track drops out."""
    ob = (_frames(OPEN_BEAM, 7) + 50 * np.arange(7)[:, None, None]).astype(np.uint16)
    ob[1, 5, 3:20] = 60000
    results = []
    for split in (True, False):
        (tmp_path / str(split)).mkdir()
        results.append(_run(pipeline, tmp_path / str(split), _frames(SAMPLE, 1), ob, _frames(0, 2), split))
    np.testing.assert_allclose(results[0].values, SAMPLE / (OPEN_BEAM + 150), rtol=1e-5)
    np.testing.assert_allclose(results[0].values, results[1].values, rtol=1e-6)
    np.testing.assert_allclose(results[0].variances, results[1].variances, rtol=1e-6)


@both_pipelines
@pytest.mark.parametrize("one_run_per_frame", [False, True])
def test_two_open_beams_are_averaged(pipeline, one_run_per_frame, tmp_path):
    """Two open beams keep their average, a gamma hit included."""
    ob = _frames(OPEN_BEAM, 2)
    ob[1, *SPOT] += 20000
    result = _run(pipeline, tmp_path, _frames(SAMPLE, 1), ob, _frames(0, 2), one_run_per_frame)
    expected = np.full((1, *SHAPE), T)
    expected[0, *SPOT] = SAMPLE / (OPEN_BEAM + 10000)
    np.testing.assert_allclose(result.values, expected, rtol=1e-5)


@pytest.mark.parametrize("exposures", [(1, 1, 1), (0.5, 0.9, 1, 1.3), (0.96, 0.97, 0.98, 1, 1.01, 1.03, 1.05)])
def test_open_beam_variance_matches_the_scatter(exposures):
    """The variance of the median matches the scatter, also with unequal exposures and a gamma hit in one frame."""
    rng = np.random.default_rng(20261229)
    level = DARK + OPEN_BEAM * np.array(exposures)[:, None, None]
    frames = rng.poisson(level, (len(exposures), 300, 300)).astype("float32")
    frames[0, :60] += 40000
    ob = sc.DataArray(sc.array(dims=["N_image", "y", "x"], values=frames, variances=frames, unit="counts"))
    dark = sc.DataArray(sc.array(dims=["y", "x"], values=np.full((300, 300), DARK, "float32"), unit="counts"))
    result = prepare_open_beam(ob, dark)
    for rows, tolerance in ((slice(60, None), 0.03), (slice(0, 60), 0.2)):
        part = result["y", rows]
        assert part.variances.mean() == pytest.approx(part.values.var(), rel=tolerance)


def _image(values):
    values = np.broadcast_to(values, SHAPE).astype(float)
    return sc.DataArray(sc.array(dims=["y", "x"], values=values, variances=values, unit="counts"))


def test_replaced_pixel_shares_no_dark_with_the_open_beam():
    """The variance of a replaced pixel has no shared-dark term; every other pixel keeps it."""
    values = np.full(SHAPE, 5500.0)
    values[SPOT] = 60000
    sample, ob, dark = _image(values), _image(10500), _image(500)
    result = normalize_with_dark(sample, ob, dark, sample_filter=apply_gamma_filter)
    independent = (values + 500) / 1e4**2 + T**2 * (10500 + 500) / 1e4**2
    shared = np.full(SHAPE, 2 * T * 500 / 1e4**2)
    shared[SPOT] = 0
    np.testing.assert_allclose(result.variances, independent - shared, rtol=1e-6)


def test_replaced_pixel_shares_no_dark_with_the_background_mean():
    """Where the filter replaced the background pixel, its dark does not reduce the variance; other images keep that."""
    values = np.full(SHAPE, 5500.0)
    values[SPOT] = 60000
    sample = sc.concat([_image(values), _image(5500)], "N_image")
    y, x = SPOT
    result = normalize_with_dark(
        sample, _image(10500), _image(500), background_roi=(x, y, x + 1, y + 1), sample_filter=apply_gamma_filter
    )
    pixel = 6000 / 5000**2 + 11000 / 1e4**2 - 2 * 500 / (5000 * 1e4)
    hit_background = 60500 / 5000**2 + 11000 / 1e4**2
    np.testing.assert_allclose(result.variances[:, 0, 0], [pixel + hit_background, 2 * pixel], rtol=1e-6)


def test_sample_filter_keeps_a_mask_named_negative():
    """A filter that replaces nothing gives the result without a filter, including the input's masks."""
    sample = _image(np.where(np.arange(SHAPE[1]) < 10, 5500, 7500))
    sample.masks["negative"] = sample.data < sc.scalar(6000.0, unit="counts")
    args = (sample, _image(10500), _image(500))
    expected = normalize_with_dark(*args, background_roi=(5, 5, 15, 15))
    result = normalize_with_dark(*args, background_roi=(5, 5, 15, 15), sample_filter=lambda data: data.copy())
    assert "negative" in result.masks
    assert sc.identical(result, expected)


def test_blank_open_beam_frame_is_outvoted():
    """A frame without beam or an image without counts does not raise or spread non-finite values."""
    frames = np.full((3, *SHAPE), 1000.0)
    frames[0] = 0
    for values in (frames, np.zeros_like(frames)):
        stack = sc.DataArray(sc.array(dims=["N_image", "y", "x"], values=values, variances=values, unit="counts"))
        result = prepare_open_beam(stack)
        np.testing.assert_allclose(result.values, values[1])
        assert np.isfinite(result.variances).all()
