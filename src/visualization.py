
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "sample_ecg.csv"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Sampling frequency
SAMPLING_RATE = 500


def load_ecg_data():

    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError("ECG data is empty")

    return df


def visualize_raw_ecg(df):

    time = df["time_seconds"].to_numpy()
    ecg = df["ecg_signal"].to_numpy()

    # Create two plots
    fig, axes = plt.subplots(
        2, 1,
        figsize=(15, 9)
    )

    # Complete 10-second ECG
    axes[0].plot(time, ecg, linewidth=1)

    axes[0].set_title("Raw ECG Signal - 10 Seconds")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude (a.u.)")
    axes[0].grid(True)

    # First 2 seconds
    mask = time <= 2

    axes[1].plot(
        time[mask],
        ecg[mask],
        linewidth=1
    )

    axes[1].set_title("Raw ECG Signal - First 2 Seconds")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude (a.u.)")
    axes[1].grid(True)

    plt.tight_layout()

    output_file = RESULTS_DIR / "raw_ecg_visualization.png"

    plt.savefig(output_file, dpi=300)

    print("Graph saved:", output_file)

    plt.show()


def main():

    print("Loading raw ECG data...")

    df = load_ecg_data()

    print("Total samples:", len(df))
    print("Duration:", df["time_seconds"].iloc[-1], "seconds")
    print("Minimum amplitude:", df["ecg_signal"].min())
    print("Maximum amplitude:", df["ecg_signal"].max())

    visualize_raw_ecg(df)


if __name__ == "__main__":
    main()
