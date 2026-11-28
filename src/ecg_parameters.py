
"""
ECG Signal Analysis: Parameter Extraction, Validation and Visualization

Extracts:
- P-wave duration
- PR interval
- QRS duration
- QT interval
- RR interval
- Heart rate

Also:
- Validates ECG wave boundaries
- Detects P-QRS overlap
- Saves beat-wise measurements
- Saves summary statistics
- Generates ECG visualization

Educational project using synthetic ECG data.
Not clinically validated.
"""

import numpy as np
import pandas as pd
import neurokit2 as nk
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================================
# CONFIGURATION
# ==========================================================

SAMPLING_RATE = 500

DELINEATION_METHOD = "dwt"

# Beat to display in detailed visualization
SELECTED_BEAT = 2


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"

RESULTS_DIR = PROJECT_DIR / "results"

DATA_FILE = DATA_DIR / "filtered_ecg.csv"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================================
# LOAD ECG DATA
# ==========================================================

def load_ecg_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"ECG file not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError("ECG data is empty")

    if "filtered_ecg" not in df.columns:
        raise ValueError(
            "Column 'filtered_ecg' not found"
        )

    ecg = df["filtered_ecg"].to_numpy(dtype=float)

    if not np.all(np.isfinite(ecg)):
        raise ValueError(
            "ECG signal contains NaN or infinite values"
        )

    return ecg


# ==========================================================
# DETECT R PEAKS
# ==========================================================

def detect_ecg_peaks(ecg_signal):

    cleaned_signal = nk.ecg_clean(
        ecg_signal,
        sampling_rate=SAMPLING_RATE
    )

    _, info = nk.ecg_peaks(
        cleaned_signal,
        sampling_rate=SAMPLING_RATE
    )

    rpeaks = np.asarray(
        info["ECG_R_Peaks"],
        dtype=int
    )

    return cleaned_signal, rpeaks


# ==========================================================
# ECG WAVE DELINEATION
# ==========================================================

def delineate_ecg_waves(cleaned_signal, rpeaks):

    _, waves = nk.ecg_delineate(
        cleaned_signal,
        rpeaks=rpeaks,
        sampling_rate=SAMPLING_RATE,
        method=DELINEATION_METHOD,
        show=False
    )

    return waves


# ==========================================================
# SAFE MARKER ACCESS
# ==========================================================

def get_marker(waves, marker_name, index):

    values = waves.get(marker_name, [])

    if index >= len(values):
        return np.nan

    value = values[index]

    if value is None or pd.isna(value):
        return np.nan

    return float(value)


# ==========================================================
# DURATION CALCULATION
# ==========================================================

def samples_to_ms(start, end):

    if not np.isfinite(start) or not np.isfinite(end):
        return np.nan

    if end <= start:
        return np.nan

    return (end - start) * 1000 / SAMPLING_RATE


# ==========================================================
# EXTRACT BEAT-WISE ECG PARAMETERS
# ==========================================================

def extract_beat_parameters(waves, rpeaks):

    beat_results = []

    for i, rpeak in enumerate(rpeaks):

        # --------------------------------------------------
        # Get ECG wave boundaries
        # --------------------------------------------------

        p_onset = get_marker(
            waves, "ECG_P_Onsets", i
        )

        p_peak = get_marker(
            waves, "ECG_P_Peaks", i
        )

        p_offset = get_marker(
            waves, "ECG_P_Offsets", i
        )

        qrs_onset = get_marker(
            waves, "ECG_R_Onsets", i
        )

        qrs_offset = get_marker(
            waves, "ECG_R_Offsets", i
        )

        t_onset = get_marker(
            waves, "ECG_T_Onsets", i
        )

        t_peak = get_marker(
            waves, "ECG_T_Peaks", i
        )

        t_offset = get_marker(
            waves, "ECG_T_Offsets", i
        )

        # --------------------------------------------------
        # Calculate ECG parameters
        # --------------------------------------------------

        p_duration = samples_to_ms(
            p_onset, p_offset
        )

        pr_interval = samples_to_ms(
            p_onset, qrs_onset
        )

        qrs_duration = samples_to_ms(
            qrs_onset, qrs_offset
        )

        qt_interval = samples_to_ms(
            qrs_onset, t_offset
        )

        # --------------------------------------------------
        # Validate P wave
        # --------------------------------------------------

        p_boundaries_valid = (
            np.isfinite(p_onset)
            and np.isfinite(p_peak)
            and np.isfinite(p_offset)
            and p_onset < p_peak < p_offset
        )

        # --------------------------------------------------
        # Validate QRS complex
        # --------------------------------------------------

        qrs_boundaries_valid = (
            np.isfinite(qrs_onset)
            and np.isfinite(rpeak)
            and np.isfinite(qrs_offset)
            and qrs_onset < rpeak < qrs_offset
        )

        # --------------------------------------------------
        # Validate T wave
        # --------------------------------------------------

        t_boundaries_valid = (
            np.isfinite(t_onset)
            and np.isfinite(t_peak)
            and np.isfinite(t_offset)
            and t_onset < t_peak < t_offset
        )

        # --------------------------------------------------
        # Check P-QRS overlap
        # --------------------------------------------------

        p_qrs_overlap = (
            np.isfinite(p_offset)
            and np.isfinite(qrs_onset)
            and p_offset > qrs_onset
        )

        if not p_boundaries_valid:
            p_status = "INVALID_P_BOUNDARIES"

        elif p_qrs_overlap:
            p_status = "P_QRS_OVERLAP"

        else:
            p_status = "VALID"

        # --------------------------------------------------
        # Missing marker information
        # --------------------------------------------------

        marker_values = {
            "P_onset": p_onset,
            "P_peak": p_peak,
            "P_offset": p_offset,
            "QRS_onset": qrs_onset,
            "QRS_offset": qrs_offset,
            "T_onset": t_onset,
            "T_peak": t_peak,
            "T_offset": t_offset
        }

        missing_markers = [
            name
            for name, value in marker_values.items()
            if not np.isfinite(value)
        ]

        # --------------------------------------------------
        # RR interval and heart rate
        # --------------------------------------------------

        if i < len(rpeaks) - 1:

            rr_interval = (
                (rpeaks[i + 1] - rpeak)
                * 1000 / SAMPLING_RATE
            )

            heart_rate = (
                60000 / rr_interval
                if rr_interval > 0
                else np.nan
            )

        else:

            rr_interval = np.nan
            heart_rate = np.nan

        # --------------------------------------------------
        # Store beat results
        # --------------------------------------------------

        beat_results.append({

            "beat_number": i + 1,

            "r_peak_sample": int(rpeak),

            "r_peak_time_seconds": rpeak / SAMPLING_RATE,

            "p_onset": p_onset,
            "p_peak": p_peak,
            "p_offset": p_offset,

            "qrs_onset": qrs_onset,
            "qrs_offset": qrs_offset,

            "t_onset": t_onset,
            "t_peak": t_peak,
            "t_offset": t_offset,

            "p_duration_ms": p_duration,
            "pr_interval_ms": pr_interval,
            "qrs_duration_ms": qrs_duration,
            "qt_interval_ms": qt_interval,

            "rr_interval_ms": rr_interval,
            "heart_rate_bpm": heart_rate,

            "p_boundaries_valid": p_boundaries_valid,
            "qrs_boundaries_valid": qrs_boundaries_valid,
            "t_boundaries_valid": t_boundaries_valid,

            "p_qrs_overlap": p_qrs_overlap,

            "p_boundary_status": p_status,

            "missing_markers": ", ".join(missing_markers)

        })

    return pd.DataFrame(beat_results)


# ==========================================================
# CREATE SUMMARY
# ==========================================================

def create_summary(beat_df):

    parameters = [
        "p_duration_ms",
        "pr_interval_ms",
        "qrs_duration_ms",
        "qt_interval_ms",
        "rr_interval_ms",
        "heart_rate_bpm"
    ]

    summary = []

    for parameter in parameters:

        values = pd.to_numeric(
            beat_df[parameter],
            errors="coerce"
        )

        values = values[np.isfinite(values)]

        summary.append({

            "parameter": parameter,

            "count": len(values),

            "average": (
                values.mean() if len(values) else np.nan
            ),

            "minimum": (
                values.min() if len(values) else np.nan
            ),

            "maximum": (
                values.max() if len(values) else np.nan
            )

        })

    return pd.DataFrame(summary)


# ==========================================================
# DISPLAY VALIDATION
# ==========================================================

def display_validation(beat_df):

    total = len(beat_df)

    print("\n" + "=" * 65)
    print("ECG BOUNDARY VALIDATION")
    print("=" * 65)

    print("Total beats:", total)

    print(
        "Valid P boundaries:",
        beat_df["p_boundaries_valid"].sum(),
        "/", total
    )

    print(
        "Valid QRS boundaries:",
        beat_df["qrs_boundaries_valid"].sum(),
        "/", total
    )

    print(
        "Valid T boundaries:",
        beat_df["t_boundaries_valid"].sum(),
        "/", total
    )

    print(
        "P-QRS overlaps:",
        beat_df["p_qrs_overlap"].sum()
    )

    print("\nP-wave boundary status:")

    print(
        beat_df["p_boundary_status"].value_counts().to_string()
    )

    print(
        "\nBeats with missing markers:",
        (beat_df["missing_markers"] != "").sum()
    )


# ==========================================================
# SAVE CSV FILES
# ==========================================================

def save_results(beat_df, summary_df):

    beat_file = DATA_DIR / "ecg_beat_parameters.csv"

    summary_file = DATA_DIR / "ecg_parameters.csv"

    beat_df.to_csv(
        beat_file,
        index=False
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\nBeat-wise results saved:", beat_file)

    print("Summary results saved:", summary_file)


# ==========================================================
# PLOT MARKERS ON FULL ECG
# ==========================================================

def plot_full_ecg(ecg, rpeaks, waves, ax):

    time = np.arange(len(ecg)) / SAMPLING_RATE

    ax.plot(
        time,
        ecg,
        linewidth=0.8,
        label="Filtered ECG"
    )

    ax.scatter(
        rpeaks / SAMPLING_RATE,
        ecg[rpeaks],
        color="red",
        marker="o",
        s=28,
        label="R peaks",
        zorder=5
    )

    markers = [
        ("ECG_P_Onsets", "P onset", "green", "^"),
        ("ECG_P_Offsets", "P offset", "orange", "v"),
        ("ECG_R_Onsets", "QRS onset", "purple", "^"),
        ("ECG_R_Offsets", "QRS offset", "brown", "v"),
        ("ECG_T_Offsets", "T offset", "magenta", "s")
    ]

    for marker_name, label, color, symbol in markers:

        values = waves.get(marker_name, [])

        valid = [
            int(v)
            for v in values
            if v is not None
            and np.isfinite(v)
            and 0 <= int(v) < len(ecg)
        ]

        if valid:

            ax.scatter(
                np.array(valid) / SAMPLING_RATE,
                ecg[valid],
                color=color,
                marker=symbol,
                s=22,
                label=label,
                zorder=4
            )

    ax.set_title("Full ECG Signal with Detected Boundaries")

    ax.set_xlabel("Time (seconds)")

    ax.set_ylabel("Amplitude")

    ax.grid(True, alpha=0.3)

    ax.legend(
        loc="upper right",
        fontsize=7,
        ncol=2
    )


# ==========================================================
# DETAILED BEAT VISUALIZATION
# ==========================================================

def plot_selected_beat(ecg, waves, rpeaks, beat_df, ax):

    beat_index = SELECTED_BEAT - 1

    if beat_index < 0 or beat_index >= len(rpeaks):

        print("Selected beat does not exist.")

        return

    rpeak = rpeaks[beat_index]

    # Plot a window around the R peak
    start = max(0, rpeak - 200)

    end = min(len(ecg), rpeak + 300)

    samples = np.arange(start, end)

    time = samples / SAMPLING_RATE

    ax.plot(
        time,
        ecg[start:end],
        linewidth=1.2,
        label="Filtered ECG"
    )

    marker_details = [
        ("ECG_P_Onsets", "P onset", "green"),
        ("ECG_P_Peaks", "P peak", "blue"),
        ("ECG_P_Offsets", "P offset", "orange"),
        ("ECG_R_Onsets", "QRS onset", "purple"),
        ("ECG_R_Offsets", "QRS offset", "brown"),
        ("ECG_T_Onsets", "T onset", "cyan"),
        ("ECG_T_Peaks", "T peak", "magenta"),
        ("ECG_T_Offsets", "T offset", "black")
    ]

    for marker_name, label, color in marker_details:

        marker = get_marker(
            waves,
            marker_name,
            beat_index
        )

        if np.isfinite(marker):

            marker = int(marker)

            if start <= marker < end:

                ax.axvline(
                    marker / SAMPLING_RATE,
                    color=color,
                    linestyle="--",
                    linewidth=1,
                    label=label
                )

    ax.axvline(
        rpeak / SAMPLING_RATE,
        color="red",
        linestyle="-.",
        linewidth=1.5,
        label="R peak"
    )

    beat = beat_df.iloc[beat_index]

    ax.set_title(
        f"Detailed ECG Boundaries - Beat {SELECTED_BEAT}"
        f" | {beat['p_boundary_status']}"
    )

    ax.set_xlabel("Time (seconds)")

    ax.set_ylabel("Amplitude")

    ax.grid(True, alpha=0.3)

    ax.legend(
        loc="upper right",
        fontsize=7,
        ncol=2
    )


# ==========================================================
# GENERATE ECG VISUALIZATION IMAGE
# ==========================================================

def generate_visualization(
    ecg,
    rpeaks,
    waves,
    beat_df,
    summary_df
):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 13),
        gridspec_kw={
            "height_ratios": [2, 2, 1]
        }
    )

    # Full ECG
    plot_full_ecg(
        ecg,
        rpeaks,
        waves,
        axes[0]
    )

    # Selected beat
    plot_selected_beat(
        ecg,
        waves,
        rpeaks,
        beat_df,
        axes[1]
    )

    # Parameter summary
    axes[2].axis("off")

    table_data = []

    for _, row in summary_df.iterrows():

        table_data.append([

            row["parameter"],

            row["count"],

            (
                f"{row['average']:.2f}"
                if pd.notna(row["average"])
                else "N/A"
            ),

            (
                f"{row['minimum']:.2f}"
                if pd.notna(row["minimum"])
                else "N/A"
            ),

            (
                f"{row['maximum']:.2f}"
                if pd.notna(row["maximum"])
                else "N/A"
            )

        ])

    table = axes[2].table(

        cellText=table_data,

        colLabels=[
            "Parameter",
            "Count",
            "Average",
            "Minimum",
            "Maximum"
        ],

        loc="center",

        cellLoc="center"

    )

    table.auto_set_font_size(False)

    table.set_fontsize(9)

    table.scale(1, 1.5)

    axes[2].set_title(
        "ECG Parameter Summary",
        pad=15
    )

    fig.suptitle(
        "ECG Signal Analysis and Wave Boundary Validation",
        fontsize=15
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    output_file = (
        RESULTS_DIR / "ecg_analysis_visualization.png"
    )

    plt.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nECG visualization saved:", output_file)

    # Display image
    plt.show()

    plt.close(fig)


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("Loading ECG data...")

    ecg_signal = load_ecg_data()

    print("Total samples:", len(ecg_signal))

    print(
        "Duration:",
        round(len(ecg_signal) / SAMPLING_RATE, 3),
        "seconds"
    )

    print("\nDetecting R peaks...")

    cleaned_signal, rpeaks = detect_ecg_peaks(
        ecg_signal
    )

    print("Detected R peaks:", len(rpeaks))

    print("\nDelineating ECG waves...")

    waves = delineate_ecg_waves(
        cleaned_signal,
        rpeaks
    )

    print("\nExtracting ECG parameters...")

    beat_df = extract_beat_parameters(
        waves,
        rpeaks
    )

    summary_df = create_summary(
        beat_df
    )

    # Display validation
    display_validation(
        beat_df
    )

    print("\nECG PARAMETER SUMMARY")

    print(
        summary_df.round(2).to_string(index=False)
    )

    # Save CSV files
    save_results(
        beat_df,
        summary_df
    )

    # Generate and display image
    generate_visualization(
        cleaned_signal,
        rpeaks,
        waves,
        beat_df,
        summary_df
    )

    print("\nECG ANALYSIS COMPLETED!")


if __name__ == "__main__":

    main()
