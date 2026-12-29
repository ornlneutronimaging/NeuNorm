"""SNS event files as rustpix writes them: scalar run metadata and no detector logs."""

import h5py
import numpy as np
import pytest
from loguru import logger

from neunorm.data_models.tof import BinningConfig
from neunorm.loaders.metadata_loader import load_metadata
from neunorm.pipelines.venus_tpx3_event import run_venus_tpx3_event_pipeline

ALL_PIXELS = np.arange(1_000_000, 1_262_144)
BINNING = BinningConfig(bins=1, bin_space="tof", tof_range=(100_000, 120_000), use_log_bin=False)


def write_run(path, event_ids, proton_charge):
    with h5py.File(path, "w") as f:
        f["entry/proton_charge"] = np.float64(proton_charge)
        f["entry/duration"] = np.float64(60.0)
        f["entry/bank100_events/event_id"] = event_ids.astype(np.uint32)
        f["entry/bank100_events/event_time_offset"] = np.full(event_ids.size, 110.0, dtype=np.float32)
        f.create_group("entry/DASlogs")
    return path


@pytest.mark.parametrize("n_runs", [1, 2])
def test_rustpix_runs_load_and_normalize(tmp_path, n_runs):
    """An extra event on ID 1000512 doubles the transmission at x=0, y=1; the charges scale it by 2."""
    samples = [write_run(tmp_path / f"s{i}.nxs.h5", np.append(ALL_PIXELS, 1_000_512), 100.0) for i in range(n_runs)]
    obs = [write_run(tmp_path / f"o{i}.nxs.h5", ALL_PIXELS, 200.0) for i in range(n_runs)]

    result = run_venus_tpx3_event_pipeline(samples, obs, BINNING, tmp_path / "out.h5")

    expected = np.full((512, 512), 2.0)
    expected[1, 0] = 4.0
    np.testing.assert_allclose(result["tof", 0].transpose(["y", "x"]).values, expected)
    assert (result.coords["proton_charge"].value, result.coords["duration"].value) == (100.0, 60.0)


def test_detector_log_in_only_one_run_is_still_an_error(tmp_path):
    runs = [write_run(tmp_path / f"r{i}.nxs.h5", ALL_PIXELS, 100.0) for i in range(2)]
    with h5py.File(runs[1], "a") as f:
        f["entry/DASlogs/BL10:Det:TH:DSPT1:TIDelay/average_value"] = [5.0]
    with pytest.raises(ValueError, match="detector_time_offset.*not found in base run"):
        run_venus_tpx3_event_pipeline(runs, runs[:1], BINNING, tmp_path / "out.h5")


@pytest.mark.parametrize("stored", [np.float64(7.0), [7.0], [7.0, 9.0]])
def test_charge_and_duration_load_as_scalar_or_first_of_an_array(tmp_path, stored):
    path = tmp_path / "run.nxs.h5"
    with h5py.File(path, "w") as f:
        f["entry/proton_charge"] = stored
        f["entry/duration"] = stored
    metadata = load_metadata(path)
    assert (metadata["proton_charge"].value, metadata["duration"].value) == (7.0, 7.0)


@pytest.mark.parametrize(
    ("sample_charge", "ob_charge", "named", "value"),
    [(0.0, 0.0, ["s.nxs.h5", "o.nxs.h5"], np.nan), (0.0, 200.0, ["s.nxs.h5"], np.inf), (100.0, 0.0, ["o.nxs.h5"], 0.0)],
)
def test_zero_proton_charge_warns_and_the_run_continues(tmp_path, sample_charge, ob_charge, named, value):
    sample = write_run(tmp_path / "s.nxs.h5", ALL_PIXELS, sample_charge)
    ob = write_run(tmp_path / "o.nxs.h5", ALL_PIXELS, ob_charge)
    messages = []
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    try:
        result = run_venus_tpx3_event_pipeline([sample], [ob], BINNING, tmp_path / "out.h5")
    finally:
        logger.remove(sink)
    warned = [message for message in messages if "proton charge" in message]
    assert len(warned) == len(named)
    assert all(name in message for name, message in zip(named, warned))
    np.testing.assert_array_equal(result.values, value)
