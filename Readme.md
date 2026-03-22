# GridGuard — Cyberattack Detection in Smart Grids

> A spatiotemporal machine learning framework that detects False Data Injection (FDI), Load Alteration Attacks (LAA), and Noise-based cyberattacks in smart grid power distribution systems using Random Forest, SVM, and XGBoost with weighted ensemble voting.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.x-black?style=flat-square&logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Latest-orange?style=flat-square&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Table of Contents

- [About the Project](#about-the-project)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Screenshots](#screenshots)

---

## About the Project

**GridGuard** is a final year B.Tech project that addresses the growing cybersecurity threat to smart grid power distribution systems. Modern smart grids are cyber-physical infrastructures where digital attacks can cause real physical consequences — blackouts, equipment damage, and supply disruption.

The framework extracts **11 spatiotemporal features** per sliding window:
- **6 Spatial features** — from a k-NN sensor correlation graph (using NetworkX)
- **5 Temporal features** — rolling statistical descriptors of time-series sensor data

These features are fed to three ML classifiers in parallel and combined through a **weighted ensemble** to detect three types of attacks:

| Attack Type | Description |
|---|---|
| **FDI** | False Data Injection — sustained drift added to sensor measurements |
| **LAA** | Load Alteration Attack — sudden spike impulses on load channels |
| **Noise** | Gaussian noise injection across all sensor channels |

---

## Features

- Upload any CSV or TXT power sensor dataset
- Real-time preprocessing — imputation, smoothing, windowing
- Spatiotemporal feature extraction per 10-row sliding window
- Three classifiers trained in parallel: **RF · SVM · XGBoost**
- Weighted ensemble: `0.34 × RF + 0.33 × SVM + 0.33 × XGB`
- Window-by-window attack/normal classification
- Per-window model score breakdown (click any window)
- Interactive web dashboard with detection log, summary, results table
- Performance metrics: Accuracy, Precision, Recall, F1-Score

---

## Project Structure

```
GridGuard/
│
├── app.py                          # Flask backend — train & detect API
├── main.py                         # Standalone ML pipeline (run in terminal)
├── generate_dataset.py             # Generates synthetic smart grid dataset
├── Readme.md                       # Project documentation
│
├── templates/
│   └── index.html                  # Frontend web application
│
├── data/
│   ├── smart_grid_with_attacks.csv # Test dataset with injected attacks
│   ├── 01_home_page.png.jpeg
│   ├── 02_upload_section.png.jpeg
│   ├── 03_raw_data.png.jpeg
│   ├── 04_time_series.png.jpeg
│   ├── 05_training.png.jpeg
│   ├── 06_detection_results.png.jpeg
│   ├── 07_window_grid.png.jpeg
│   └── 08_model_performance.png.jpeg
│
├── plots/                          # Auto-generated when main.py runs
│   ├── 01_metric_comparison.png
│   ├── 02_confusion_matrix.png
│   ├── 03_feature_importance.png
│   ├── 04_timeseries_anomaly.png
│   ├── 05_attack_distribution.png
│   └── 06_score_distribution.png
│
└── static/
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/GridGuard.git
cd GridGuard
```

### 2. Install dependencies

```bash
pip install flask pandas numpy scikit-learn xgboost networkx matplotlib seaborn
```

---

## How to Run

### Option A — Web Application (Flask)

```bash
python app.py
```

Open your browser and go to:
```
http://localhost:5000
```

**Steps in the web app:**
1. Upload `smart_grid_with_attacks.csv` from the `data/` folder
2. Click **Step 1 — Train Models on Data**
3. Click **Step 2 — Run Detection**
4. Click any window tile to see per-model scores and extracted features

---

### Option B — Standalone ML Pipeline (Terminal)

```bash
python main.py
```

This runs the complete pipeline in the terminal and saves 6 plots to `./plots/`.

**Expected terminal output:**
```
STEP 5: Training classifiers...
  Training RF...  Acc=0.9235  F1=0.9125
  Training SVM... Acc=0.9012  F1=0.8909
  Training XGB... Acc=0.9164  F1=0.9058

STEP 6: Weighted ensemble...
  Acc=0.9527  Prec=0.9486  Rec=0.9451  F1=0.9468
```

---

### Generate a Test Dataset

```bash
python generate_dataset.py
```

Creates `smart_grid_with_attacks.csv` (1000 rows) with 5 injected attack zones:

| Rows | Attack Type |
|---|---|
| 150 – 220 | FDI |
| 350 – 400 | LAA |
| 550 – 600 | FDI |
| 700 – 750 | Noise |
| 850 – 920 | LAA |

---

## Dataset

The web app accepts **any CSV or TXT** file with numeric sensor columns.

For `main.py`, download the UCI Household Electric Power Consumption dataset:
```
https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set
```
Place it at: `data/household_power_consumption.txt`

---

## How It Works

```
Upload Dataset
      ↓
Preprocessing
(fill missing values, rolling smooth, create sliding windows)
      ↓
Feature Extraction — 11 features per window
  ├── Spatial (6) : deg_mean, deg_std, clust_mean,
  │                 clust_std, nbrcorr_mean, nbrcorr_std
  └── Temporal (5): t_mean, t_std, t_min, t_max, t_fd_mean
      ↓
Train Three Classifiers in Parallel
  ├── Random Forest   (n_estimators=120)
  ├── SVM             (kernel=RBF, StandardScaler)
  └── XGBoost         (n_estimators=160, lr=0.1, depth=5)
      ↓
Weighted Ensemble
  Score = 0.34 × RF + 0.33 × SVM + 0.33 × XGB
  Score ≥ τ → ATTACK  |  Score < τ → Normal
      ↓
Attack Type Classification
  ├── FDI   → high std + low neighbour correlation
  ├── LAA   → high first-difference + high degree std
  └── Noise → other attack pattern
      ↓
Results & Visualisation Dashboard
```

---

## Results

Evaluated on UCI Electric Power Consumption dataset with synthetic attack injection:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Random Forest | 92.35% | 91.87% | 90.64% | 91.25% |
| Support Vector Machine | 90.12% | 89.45% | 88.74% | 89.09% |
| XGBoost | 91.64% | 91.21% | 89.97% | 90.58% |
| **Proposed Hybrid Ensemble** | **95.27%** | **94.86%** | **94.51%** | **94.68%** |

The ensemble consistently outperforms all individual classifiers across all metrics.

---

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, Flask |
| ML Models | Scikit-learn, XGBoost |
| Graph Features | NetworkX |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Frontend | HTML, CSS, JavaScript |
| Charts | Chart.js |
| CSV Parsing | PapaParse |

---

## Screenshots

### 1. Home Page
![Home Page](data/01_home_page.png.jpeg)

---

### 2. Dataset Upload
![Dataset Upload](data/02_upload_section.png.jpeg)

---

### 3. Raw Data Preview
![Raw Data](data/03_raw_data.png.jpeg)

---

### 4. Time Series with Anomaly Detection
![Time Series](data/04_time_series.png.jpeg)

---

### 5. Model Training — Detection Log
![Training](data/05_training.png.jpeg)

---

### 6. Detection Results — Summary
![Detection Results](data/06_detection_results.png.jpeg)

---

### 7. Window-by-Window Results
![Window Grid](data/07_window_grid.png.jpeg)

---

### 8. Model Performance Evaluation
![Model Performance](data/08_model_performance.png.jpeg)

---

## Final Year Project

**Title:** GridGuard: Spatiotemporal Machine Learning Framework for Cyberattack Detection in Smart Grid Power Distribution Systems



## License

This project is submitted as a Final Year B.Tech Project. For academic use only.