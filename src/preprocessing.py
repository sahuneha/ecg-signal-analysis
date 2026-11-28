
"""
ECG Signal Preprocessing

Operations:
1. Load raw ECG signal
2. Remove baseline wander
3. Remove 50 Hz power-line interference
4. Apply bandpass filter
5. Save filtered ECG data
6. Compare raw and filtered signals
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
from pathlib import Path


# ==========================================================
# CONFIGURATION
# ==========================================================

SAMPLING_RATE = 500

LOWCUT = 0.5
HIGHCUT = 40.0

POWERLINE_FREQ = 50.0

FILTER_ORDER = 4


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "sample_ecg.csv"

RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================================
# LOAD ECG DATA
# ==========================================================

def load_ecg_data():

    df = pd.read_csv(DATA_FILE)

    if "ecg_signal" not in df.columns:
        raise ValueError("ECG signal column not found")

    if df.empty:
        raise ValueError("ECG data is empty")

    return df


# ==========================================================
# BANDPASS FILTER
# ==========================================================

def bandpass_filter(signal):

    nyquist = SAMPLING_RATE / 2

    low = LOWCUT / nyquist
    high = HIGHCUT / nyquist

    sos = butter(
        FILTER_ORDER,
        [low, high],
        btype="bandpass",
        output="sos"
    )

    filtered_signal = sosfiltfilt(sos, signal)

    return filtered_signal


# ==========================================================
# POWERLINE NOTCH FILTER
# ==========================================================

def notch_filter(signal):

    b, a = iirnotch(
        w0=POWERLINE_FREQ,
        Q=30,
        fs=SAMPLING_RATE
    )

    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal


# ==========================================================
# ECG PREPROCESSING
# ==========================================================

def preprocess_ecg(raw_signal):

    # Step 1: Remove baseline wander and
    # attenuate high-frequency noise
    filtered = bandpass_filter(raw_signal)

    # Step 2: Remove 50 Hz interference
    filtered = notch_filter(filtered)

    return filtered


# ==========================================================
# SAVE FILTERED ECG
# ==========================================================

def save_filtered_ecg(time, filtered_signal):

    df = pd.DataFrame({

        "time_seconds": time,

        "filtered_ecg": filtered_signal

    })

    output_file = DATA_FILE.parent / "filtered_ecg.csv"

    df.to_csv(output_file, index=False)

    print("Filtered ECG saved:", output_file)


# ==========================================================
# VISUALIZE RAW VS FILTERED ECG
# ==========================================================

def plot_comparison(time, raw_signal, filtered_signal):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(15, 9),
        sharex=True
    )

    axes[0].plot(
        time,
        raw_signal,
        linewidth=1
    )

    axes[0].set_title("Raw ECG Signal")
    axes[0].set_ylabel("Amplitude (a.u.)")
    axes[0].grid(True)

    axes[1].plot(
        time,
        filtered_signal,
        linewidth=1
    )

    axes[1].set_title("Filtered ECG Signal")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude (a.u.)")
    axes[1].grid(True)

    plt.tight_layout()

    output_file = RESULTS_DIR / "raw_vs_filtered_ecg.png"

    plt.savefig(output_file, dpi=300)

    print("Comparison graph saved:", output_file)

    plt.show()


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def main():

    print("\nLoading raw ECG data...")

    df = load_ecg_data()

    time = df["time_seconds"].to_numpy()

    raw_signal = df["ecg_signal"].to_numpy(dtype=float)

    print("Raw ECG loaded:", len(raw_signal), "samples")

    print("\nApplying ECG preprocessing...")

    filtered_signal = preprocess_ecg(raw_signal)

    print("Preprocessing completed!")

    save_filtered_ecg(time, filtered_signal)

    plot_comparison(
        time,
        raw_signal,
        filtered_signal
    )


if __name__ == "__main__":

    main()
