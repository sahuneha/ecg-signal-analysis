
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
