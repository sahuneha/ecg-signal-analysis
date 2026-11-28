
"""
Project: ECG Signal Processing and Analysis Using Python
Module: Synthetic ECG Data Generation

Purpose:
1. Generate synthetic ECG signal.
2. Create time values.
3. Save ECG data into a CSV file.
4. Display basic information about the generated signal.

Sampling frequency: 500 Hz
Duration: 10 seconds
Heart rate: 75 BPM

Note:
This is synthetic educational data, not real patient data.
"""

import numpy as np
import pandas as pd
import neurokit2 as nk

from pathlib import Path


# ==========================================================
# 1. ECG CONFIGURATION
# ==========================================================

SAMPLING_RATE = 500       # Samples per second (Hz)
DURATION = 10             # Signal duration in seconds
HEART_RATE = 75           # Simulated heart rate (BPM)

RANDOM_STATE = 42


# ==========================================================
# 2. CREATE OUTPUT DIRECTORY
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 3. GENERATE SYNTHETIC ECG SIGNAL
# ==========================================================

def generate_ecg_signal():

    print("\nGenerating synthetic ECG signal...")

    ecg_signal = nk.ecg_simulate(
        duration=DURATION,
        sampling_rate=SAMPLING_RATE,
        heart_rate=HEART_RATE,
        random_state=RANDOM_STATE,
        method="ecgsyn"
    )

    return np.asarray(ecg_signal)


# ==========================================================
# 4. GENERATE TIME AXIS
# ==========================================================

def generate_time_axis(number_of_samples):

    time_values = (
        np.arange(number_of_samples) / SAMPLING_RATE
    )

    return time_values


# ==========================================================
# 5. CREATE ECG DATAFRAME
# ==========================================================

def create_ecg_dataframe(ecg_signal, time_values):

    df = pd.DataFrame({

        "time_seconds": time_values,

        "ecg_signal": ecg_signal

    })

    return df


# ==========================================================
# 6. SAVE ECG DATA INTO CSV
# ==========================================================

def save_ecg_data(df):

    output_file = DATA_DIR / "sample_ecg.csv"

    df.to_csv(output_file, index=False)

    print("\nECG data saved successfully!")

    print("File location:", output_file)

    return output_file


# ==========================================================
# 7. DISPLAY ECG INFORMATION
# ==========================================================

def display_ecg_information(df):

    print("\n" + "=" * 55)

    print("SYNTHETIC ECG INFORMATION")

    print("=" * 55)

    print(f"Sampling frequency : {SAMPLING_RATE} Hz")

    print(f"Duration           : {DURATION} seconds")

    print(f"Heart rate         : {HEART_RATE} BPM")

    print(f"Total samples      : {len(df)}")

    print(
        f"Signal minimum     : {df['ecg_signal'].min():.4f}"
    )

    print(
        f"Signal maximum     : {df['ecg_signal'].max():.4f}"
    )

    print(
        f"Signal mean        : {df['ecg_signal'].mean():.4f}"
    )

    print("\nFirst five ECG samples:")

    print(df.head())

    print("\n" + "=" * 55)


# ==========================================================
# 8. MAIN FUNCTION
# ==========================================================

def main():

    ecg_signal = generate_ecg_signal()

    time_values = generate_time_axis(
        len(ecg_signal)
    )

    df = create_ecg_dataframe(
        ecg_signal,
        time_values
    )

    save_ecg_data(df)

    display_ecg_information(df)

    print("\nECG DATA GENERATION COMPLETED!")


# ==========================================================
# 9. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
