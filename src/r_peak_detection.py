
"""
ECG R-Peak Detection

1. Load filtered ECG data
2. Detect R peaks
3. Calculate RR intervals
4. Calculate heart rate
5. Save detection results
6. Plot detected R peaks
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk

from pathlib import Path


# ==========================================================
# CONFIGURATION
# ==========================================================

SAMPLING_RATE = 500

MIN_HEART_RATE = 40
MAX_HEART_RATE = 200


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "filtered_ecg.csv"

RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================================
# LOAD FILTERED ECG
# ==========================================================

def load_ecg_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Filtered ECG not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError("Filtered ECG data is empty")

    return df


# ==========================================================
# DETECT R PEAKS
# ==========================================================

def detect_r_peaks(ecg_signal):

    cleaned_signal = nk.ecg_clean(
        ecg_signal,
        sampling_rate=SAMPLING_RATE,
        method="neurokit"
    )

    signals, info = nk.ecg_peaks(
        cleaned_signal,
        sampling_rate=SAMPLING_RATE,
        method="neurokit"
    )

    r_peak_indices = np.asarray(info["ECG_R_Peaks"])

    return cleaned_signal, r_peak_indices


# ==========================================================
# CALCULATE RR INTERVALS
# ==========================================================

def calculate_rr_intervals(r_peak_indices):

    rr_intervals = (
        np.diff(r_peak_indices) / SAMPLING_RATE
    )

    rr_intervals_ms = rr_intervals * 1000

    return rr_intervals_ms


# ==========================================================
# CALCULATE HEART RATE
# ==========================================================

def calculate_heart_rate(rr_intervals_ms):

    if len(rr_intervals_ms) == 0:
        return np.array([])

    valid_rr = (
        (rr_intervals_ms >= 60000 / MAX_HEART_RATE) &
        (rr_intervals_ms <= 60000 / MIN_HEART_RATE)
    )

    valid_rr_intervals = rr_intervals_ms[valid_rr]

    heart_rate = 60000 / valid_rr_intervals

    return heart_rate


# ==========================================================
# SAVE R PEAK RESULTS
# ==========================================================

def save_r_peak_results(
    time,
    cleaned_signal,
    r_peak_indices,
    rr_intervals_ms,
    heart_rate
):

    peak_times = time[r_peak_indices]

    r_peak_df = pd.DataFrame({

        "r_peak_number": np.arange(
            1, len(r_peak_indices) + 1
        ),

        "r_peak_sample": r_peak_indices,

        "r_peak_time_seconds": peak_times,

        "r_peak_amplitude": cleaned_signal[r_peak_indices]

    })

    r_peak_df.to_csv(
        DATA_FILE.parent / "r_peak_results.csv",
        index=False
    )

    rr_df = pd.DataFrame({

        "rr_interval_ms": rr_intervals_ms

    })

    rr_df.to_csv(
        DATA_FILE.parent / "rr_intervals.csv",
        index=False
    )

    hr_df = pd.DataFrame({

        "heart_rate_bpm": heart_rate

    })

    hr_df.to_csv(
        DATA_FILE.parent / "heart_rate.csv",
        index=False
    )

    print("\nR-peak and HR results saved successfully!")


# ==========================================================
# VISUALIZE R PEAKS
# ==========================================================

def plot_r_peaks(time, cleaned_signal, r_peak_indices):

    plt.figure(figsize=(15, 5))

    plt.plot(
        time,
        cleaned_signal,
        label="Cleaned ECG",
        linewidth=1
    )

    plt.scatter(
        time[r_peak_indices],
        cleaned_signal[r_peak_indices],
        color="red",
        marker="o",
        label="Detected R Peaks",
        zorder=3
    )

    plt.title("ECG R-Peak Detection")

    plt.xlabel("Time (seconds)")

    plt.ylabel("Amplitude (a.u.)")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    output_file = RESULTS_DIR / "r_peak_detection.png"

    plt.savefig(output_file, dpi=300)

    print("R-peak graph saved:", output_file)

    plt.show()


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def main():

    print("\nLoading filtered ECG...")

    df = load_ecg_data()

    time = df["time_seconds"].to_numpy()

    filtered_signal = df["filtered_ecg"].to_numpy()

    print("Total samples:", len(filtered_signal))

    print("\nDetecting R peaks...")

    cleaned_signal, r_peak_indices = detect_r_peaks(
        filtered_signal
    )

    print("R peaks detected:", len(r_peak_indices))

    rr_intervals_ms = calculate_rr_intervals(
        r_peak_indices
    )

    heart_rate = calculate_heart_rate(
        rr_intervals_ms
    )

    if len(rr_intervals_ms) > 0:

        print("\nRR interval statistics")

        print(
            "Average RR:",
            round(np.mean(rr_intervals_ms), 2),
            "ms"
        )

        print(
            "Minimum RR:",
            round(np.min(rr_intervals_ms), 2),
            "ms"
        )

        print(
            "Maximum RR:",
            round(np.max(rr_intervals_ms), 2),
            "ms"
        )

    if len(heart_rate) > 0:

        print("\nHeart Rate Statistics")

        print(
            "Average HR:",
            round(np.mean(heart_rate), 2),
            "BPM"
        )

        print(
            "Minimum HR:",
            round(np.min(heart_rate), 2),
            "BPM"
        )

        print(
            "Maximum HR:",
            round(np.max(heart_rate), 2),
            "BPM"
        )

    save_r_peak_results(
        time,
        cleaned_signal,
        r_peak_indices,
        rr_intervals_ms,
        heart_rate
    )

    plot_r_peaks(
        time,
        cleaned_signal,
        r_peak_indices
    )

    print("\nR-PEAK DETECTION COMPLETED!")


if __name__ == "__main__":

    main()
