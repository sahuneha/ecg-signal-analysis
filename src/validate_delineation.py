
"""
ECG Wave Delineation Validation

Purpose:
1. Load filtered ECG signal.
2. Detect R peaks.
3. Identify P, QRS and T boundaries.
4. Plot detected boundaries.
5. Calculate individual beat measurements.
6. Save validation results.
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
DISPLAY_DURATION = 5


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "filtered_ecg.csv"

RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================================
# LOAD ECG
# ==========================================================

def load_ecg():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    time = df["time_seconds"].to_numpy()

    signal = df["filtered_ecg"].to_numpy()

    return time, signal


# ==========================================================
# DETECT R PEAKS
# ==========================================================

def detect_peaks(signal):

    cleaned = nk.ecg_clean(
        signal,
        sampling_rate=SAMPLING_RATE
    )

    _, info = nk.ecg_peaks(
        cleaned,
        sampling_rate=SAMPLING_RATE
    )

    return cleaned, info["ECG_R_Peaks"]


# ==========================================================
# DELINEATE ECG WAVES
# ==========================================================

def delineate_waves(cleaned, rpeaks):

    _, waves = nk.ecg_delineate(
        cleaned,
        rpeaks=rpeaks,
        sampling_rate=SAMPLING_RATE,
        method="dwt",
        show=False
    )

    return waves


# ==========================================================
# GET VALID BOUNDARY PAIRS
# ==========================================================

def get_valid_pairs(start_points, end_points):

    start_points = np.asarray(start_points, dtype=float)

    end_points = np.asarray(end_points, dtype=float)

    count = min(len(start_points), len(end_points))

    pairs = []

    for i in range(count):

        start = start_points[i]
        end = end_points[i]

        if not np.isfinite(start) or not np.isfinite(end):
            continue

        if start < 0 or end >= 10**9:
            continue

        if end <= start:
            continue

        pairs.append((int(start), int(end)))

    return pairs


# ==========================================================
# CALCULATE INTERVALS
# ==========================================================

def calculate_measurements(waves):

    definitions = {
        "P_duration_ms": (
            "ECG_P_Onsets",
            "ECG_P_Offsets"
        ),

        "PR_interval_ms": (
            "ECG_P_Onsets",
            "ECG_R_Onsets"
        ),

        "QRS_duration_ms": (
            "ECG_R_Onsets",
            "ECG_R_Offsets"
        ),

        "QT_interval_ms": (
            "ECG_R_Onsets",
            "ECG_T_Offsets"
        )
    }

    rows = []

    for parameter, (start_key, end_key) in definitions.items():

        pairs = get_valid_pairs(
            waves[start_key],
            waves[end_key]
        )

        for beat_number, (start, end) in enumerate(pairs, 1):

            duration = (
                (end - start) / SAMPLING_RATE
            ) * 1000

            rows.append({
                "parameter": parameter,
                "beat_number": beat_number,
                "start_sample": start,
                "end_sample": end,
                "duration_ms": duration
            })

    return pd.DataFrame(rows)


# ==========================================================
# PLOT ECG BOUNDARIES
# ==========================================================

def plot_boundaries(time, signal, waves):

    marker_definitions = {
        "P onset": ("ECG_P_Onsets", "o"),
        "P offset": ("ECG_P_Offsets", "s"),
        "QRS onset": ("ECG_R_Onsets", "^"),
        "QRS offset": ("ECG_R_Offsets", "v"),
        "T offset": ("ECG_T_Offsets", "D")
    }

    mask = time <= DISPLAY_DURATION

    plt.figure(figsize=(16, 7))

    plt.plot(
        time[mask],
        signal[mask],
        label="Filtered ECG",
        linewidth=1.2
    )

    for label, (key, marker) in marker_definitions.items():

        indices = np.asarray(waves[key], dtype=float)

        indices = indices[np.isfinite(indices)].astype(int)

        indices = indices[
            (indices >= 0) & (indices < len(signal))
        ]

        indices = indices[
            time[indices] <= DISPLAY_DURATION
        ]

        plt.scatter(
            time[indices],
            signal[indices],
            marker=marker,
            s=55,
            label=label
        )

    plt.title("ECG Wave Boundary Validation")

    plt.xlabel("Time (seconds)")

    plt.ylabel("Amplitude (a.u.)")

    plt.grid(True)

    plt.legend(ncol=3)

    plt.tight_layout()

    output = RESULTS_DIR / "ecg_boundary_validation.png"

    plt.savefig(output, dpi=300)

    print("Validation graph saved:", output)

    plt.show()


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\nLoading ECG signal...")

    time, signal = load_ecg()

    cleaned, rpeaks = detect_peaks(signal)

    print("R peaks detected:", len(rpeaks))

    print("\nDelineating ECG waves...")

    waves = delineate_waves(cleaned, rpeaks)

    print("\nCalculating individual measurements...")

    measurements = calculate_measurements(waves)

    output = DATA_FILE.parent / "ecg_validation.csv"

    measurements.to_csv(output, index=False)

    print("\nIndividual beat measurements:")

    if measurements.empty:
        print("No valid measurements detected.")
    else:
        print(measurements.to_string(index=False))

        print("\nParameter summary:")

        print(
            measurements.groupby("parameter")["duration_ms"]
            .agg(["count", "mean", "min", "max"])
            .round(2)
        )

    print("\nSaving boundary visualization...")

    plot_boundaries(time, cleaned, waves)

    print("\nECG VALIDATION COMPLETED!")


if __name__ == "__main__":
    main()
