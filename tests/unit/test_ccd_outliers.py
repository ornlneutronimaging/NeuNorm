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

both_pipelines = pytest.mark.parametrize("pipeline", PIPELINES)


def _frames(level, n, hot=0):
    frames = np.full((n, *SHAPE), DARK + level, dtype=np.uint16)
    frames[:, *SPOT] += hot
    return frames


def _run(pipeline, tmp_path, sample, ob, dark=None, **kwargs):
    paths = {}
    for family, frames in (("sample", sample), ("ob", ob), ("dark", dark)):
        paths[family] = []
        for i, frame in enumerate(() if frames is None else frames):
            paths[family].append(tmp_path / f"{family}_{i}.tiff")
            tags = [(65027, "s", 0, "ExposureTime:30.0", True), (65029, "s", 0, "IntegratedPCharge:0.1", True)]
            tifffile.imwrite(paths[family][-1], frame, extratags=tags, metadata=None)
    return PIPELINES[pipeline](
        [paths["sample"]], [paths["ob"]], [paths["dark"]] if dark is not None else None, tmp_path / "t.h5", **kwargs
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
def test_two_open_beams_are_averaged(pipeline, tmp_path):
    """Two open beams keep their average, a gamma hit included."""
    ob = _frames(OPEN_BEAM, 2)
    ob[1, *SPOT] += 20000
    result = _run(pipeline, tmp_path, _frames(SAMPLE, 1), ob, _frames(0, 2))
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


def test_replaced_pixel_shares_no_dark_with_the_open_beam():
    """The variance of a replaced pixel has no shared-dark term; every other pixel keeps it."""

    def image(values):
        return sc.DataArray(sc.array(dims=["y", "x"], values=values, variances=values, unit="counts"))

    values = np.full(SHAPE, 5500.0)
    values[SPOT] = 60000
    sample, ob, dark = image(values), image(np.full(SHAPE, 10500.0)), image(np.full(SHAPE, 500.0))
    result = normalize_with_dark(sample, ob, dark, sample_filter=apply_gamma_filter)
    independent = (values + 500) / 1e4**2 + T**2 * (10500 + 500) / 1e4**2
    shared = np.full(SHAPE, 2 * T * 500 / 1e4**2)
    shared[SPOT] = 0
    np.testing.assert_allclose(result.variances, independent - shared, rtol=1e-6)


def test_blank_open_beam_frame_is_outvoted():
    """A frame without beam or an image without counts does not raise or spread non-finite values."""
    frames = np.full((3, *SHAPE), 1000.0)
    frames[0] = 0
    for values in (frames, np.zeros_like(frames)):
        stack = sc.DataArray(sc.array(dims=["N_image", "y", "x"], values=values, variances=values, unit="counts"))
        result = prepare_open_beam(stack)
        np.testing.assert_allclose(result.values, values[1])
        assert np.isfinite(result.variances).all()
