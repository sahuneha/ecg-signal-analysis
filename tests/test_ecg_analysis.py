
import numpy as np
import pandas as pd
import pytest

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "sample_ecg.csv"
FILTERED_FILE = BASE_DIR / "data" / "filtered_ecg.csv"


def test_sample_ecg_file_exists():
    """Check that the synthetic ECG dataset exists."""
    assert DATA_FILE.exists()


def test_sample_ecg_columns():
    """Check the required ECG dataset columns."""
    df = pd.read_csv(DATA_FILE)

    assert "time_seconds" in df.columns
    assert "ecg_signal" in df.columns


def test_sample_ecg_has_valid_data():
    """Check that the ECG signal contains valid numerical values."""
    df = pd.read_csv(DATA_FILE)

    assert len(df) > 0
    assert np.isfinite(df["time_seconds"]).all()
    assert np.isfinite(df["ecg_signal"]).all()


def test_sampling_frequency():
    """Check the expected sampling frequency."""
    df = pd.read_csv(DATA_FILE)

    time = df["time_seconds"].to_numpy()
    sampling_frequency = 1 / np.mean(np.diff(time))

    assert sampling_frequency == pytest.approx(500, abs=0.1)


def test_ecg_duration():
    """Check that the synthetic ECG is approximately 10 seconds."""
    df = pd.read_csv(DATA_FILE)

    duration = df["time_seconds"].iloc[-1] - df["time_seconds"].iloc[0]

    assert duration == pytest.approx(9.998, abs=0.01)


def test_filtered_ecg_file_exists():
    """Check that preprocessing generated a filtered ECG file."""
    assert FILTERED_FILE.exists()


def test_filtered_ecg_has_valid_data():
    """Check filtered ECG values."""
    df = pd.read_csv(FILTERED_FILE)

    assert "filtered_ecg" in df.columns
    assert "time_seconds" in df.columns

    assert len(df) > 0
    assert np.isfinite(df["filtered_ecg"]).all()
    assert np.isfinite(df["time_seconds"]).all()



# --------------------------------------------------
# R-PEAK DETECTION VALIDATION
# --------------------------------------------------

R_PEAK_FILE = BASE_DIR / "data" / "r_peak_results.csv"
RR_FILE = BASE_DIR / "data" / "rr_intervals.csv"
HR_FILE = BASE_DIR / "data" / "heart_rate.csv"


def test_r_peak_file_exists():
    """Check R-peak results file."""
    assert R_PEAK_FILE.exists()


def test_r_peak_columns():
    """Check required R-peak columns."""
    df = pd.read_csv(R_PEAK_FILE)

    required_columns = [
        "r_peak_number",
        "r_peak_sample",
        "r_peak_time_seconds",
        "r_peak_amplitude"
    ]

    for column in required_columns:
        assert column in df.columns


def test_r_peak_positions_are_valid():
    """Check R-peak sample positions."""
    df = pd.read_csv(R_PEAK_FILE)

    signal_df = pd.read_csv(FILTERED_FILE)

    peaks = df["r_peak_sample"].to_numpy()

    assert len(peaks) > 0
    assert np.all(peaks >= 0)
    assert np.all(peaks < len(signal_df))


def test_r_peaks_are_unique():
    """Check that R-peaks are not duplicated."""
    df = pd.read_csv(R_PEAK_FILE)

    peaks = df["r_peak_sample"].to_numpy()

    assert len(peaks) == len(np.unique(peaks))


def test_r_peak_times_are_ordered():
    """Check chronological order of detected R-peaks."""
    df = pd.read_csv(R_PEAK_FILE)

    times = df["r_peak_time_seconds"].to_numpy()

    assert np.all(np.diff(times) > 0)


def test_rr_intervals_are_positive():
    """Check RR intervals."""
    df = pd.read_csv(RR_FILE)

    rr = df["rr_interval_ms"].to_numpy()

    assert len(rr) > 0
    assert np.all(rr > 0)
    assert np.isfinite(rr).all()


def test_heart_rate_is_valid():
    """Check calculated heart rate."""
    df = pd.read_csv(HR_FILE)

    hr = df["heart_rate_bpm"].to_numpy()

    assert len(hr) > 0
    assert np.all(hr > 0)
    assert np.isfinite(hr).all()


def test_heart_rate_matches_rr_interval():
    """Verify HR = 60000 / RR interval."""
    rr_df = pd.read_csv(RR_FILE)
    hr_df = pd.read_csv(HR_FILE)

    rr = rr_df["rr_interval_ms"].to_numpy()
    hr = hr_df["heart_rate_bpm"].to_numpy()

    assert len(rr) == len(hr)

    expected_hr = 60000 / rr

    np.testing.assert_allclose(
        hr,
        expected_hr,
        rtol=1e-4
    )

