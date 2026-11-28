# ECG Signal Analysis Using Python

A Python-based ECG signal-processing project for generating, visualizing, filtering, and analyzing synthetic electrocardiogram (ECG) signals.

## Project Overview

This project demonstrates an ECG signal-processing workflow using Python. It focuses on extracting important ECG features and calculating basic cardiac timing parameters from a synthetic ECG signal.

The project uses **NeuroKit2, NumPy, Pandas, SciPy, and Matplotlib**.

## Features

- Generate synthetic ECG signals.
- Visualize raw ECG signals.
- Apply Butterworth bandpass filtering.
- Apply 50 Hz notch filtering.
- Detect R-peaks using NeuroKit2.
- Calculate RR intervals and heart rate.
- Identify P-wave, QRS-complex, and T-wave boundaries.
- Calculate beat-wise ECG parameters.
- Generate ECG analysis plots and CSV reports.
- Validate detected ECG boundaries.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| NumPy | Numerical calculations |
| Pandas | Data processing |
| SciPy | Signal filtering |
| NeuroKit2 | ECG processing and delineation |
| Matplotlib | ECG visualization |

## Project Structure

```text
ecg-signal-analysis/
│
├── data/
│   ├── sample_ecg.csv
│   ├── filtered_ecg.csv
│   ├── ecg_beat_parameters.csv
│   └── ecg_parameters.csv
│
├── src/
│   ├── visualization.py
│   ├── preprocessing.py
│   ├── r_peak_detection.py
│   └── ecg_parameters.py
│
├── results/
│   ├── raw_ecg_visualization.png
│   ├── raw_vs_filtered_ecg.png
│   └── ecg_analysis_visualization.png
│
├── tests/
│
├── generate_sample_data.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ecg-signal-analysis.git
cd ecg-signal-analysis
```

### 2. Create a virtual environment

```bash
python -m venv ecg_env
```

### 3. Activate the environment

Windows:

```bash
python -m venv ecg_env
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Project

Run these commands from the project root directory in the following order:

```bash
python generate_sample_data.py
python src/visualization.py
python src/preprocessing.py
python src/r_peak_detection.py
python src/ecg_parameters.py
```

Generated CSV files will be saved in the `data/` folder, and visualization images will be saved in the `results/` folder.

## ECG Parameters Analyzed

| Parameter | Description |
|---|---|
| P-wave duration | Duration of the P-wave |
| PR interval | Time from P-wave onset to QRS onset |
| QRS duration | Duration of the QRS complex |
| QT interval | Time from QRS onset to T-wave offset |
| RR interval | Time between consecutive R-peaks |
| Heart rate | Heart rate calculated from RR intervals |

## Synthetic ECG Dataset

The initial dataset is generated using NeuroKit2's ECG simulation functionality.

- Sampling frequency: 500 Hz
- Signal duration: 10 seconds
- Configured heart rate: 75 BPM
- Dataset size: 5,000 samples

## Limitations and Disclaimer

- This project currently uses synthetic ECG data for educational and portfolio purposes.
- ECG boundary detection and calculated intervals have not been clinically validated.
- Signal-processing parameters may need adjustment for different ECG devices and datasets.
- This project is not intended for medical diagnosis or clinical decision-making.
- No patient-identifiable or confidential healthcare data should be uploaded to this repository.

## Future Improvements

- Improve P, Q, R, S, and T wave detection.
- Add waveform amplitude measurements.
- Add statistical analysis of ECG parameters.
- Compare different ECG delineation methods.
- Add automated ECG feature extraction.
- Explore machine learning for ECG classification.
- Add unit tests and automated validation.

## Author

Python | ECG Signal Processing | Healthcare Data Analysis | Machine Learning