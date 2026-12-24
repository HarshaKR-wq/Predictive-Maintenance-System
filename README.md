# ⚙️ Predictive Maintenance System

An end-to-end Machine Learning application that predicts the **Remaining Useful Life (RUL)** of aircraft engines using sensor data. The system uses XGBoost to estimate how many operational cycles an engine may have remaining before failure and provides an interactive Streamlit dashboard for engine health monitoring.

## 📌 Project Overview

Unexpected equipment failures can lead to costly repairs, operational downtime, and safety risks. Predictive maintenance uses historical and sensor information to estimate equipment degradation and support maintenance planning.

This project develops a machine learning-based predictive maintenance system using the **NASA C-MAPSS FD001 dataset**. It analyzes engine operating conditions and sensor measurements to estimate Remaining Useful Life (RUL).

## 🎯 Problem Statement

The objective is to predict the Remaining Useful Life of an aircraft engine based on its sensor readings and operational cycles.

The system aims to:

- Estimate the remaining operational cycles of an engine.
- Identify engines that may require maintenance attention.
- Monitor engine health through an interactive dashboard.
- Support data-driven maintenance planning.

## 📂 Dataset

**NASA C-MAPSS – FD001**

The dataset contains simulated aircraft engine degradation data provided by NASA.

| Dataset | Description |
|---|---|
| `train_FD001.txt` | Engine run-to-failure training data |
| `test_FD001.txt` | Partial engine operational histories |
| `RUL_FD001.txt` | Actual remaining useful life values for test engines |

**Dataset characteristics:**

- 100 training engines.
- 100 test engines.
- 21 sensor measurements.
- 3 operational settings.
- 1 engine identifier.
- 1 operating condition and 1 fault mode.

## 🛠️ Technologies Used

- **Python** – Programming language
- **Pandas & NumPy** – Data manipulation and numerical computing
- **Matplotlib & Seaborn** – Exploratory data analysis
- **Scikit-learn** – Data preprocessing and model evaluation
- **XGBoost** – Remaining Useful Life prediction
- **Plotly** – Interactive visualizations
- **Streamlit** – Interactive dashboard
- **Joblib** – Model serialization

## 🔄 Project Workflow

1. **Data Understanding:** Examined dataset structure, engine histories, sensor measurements, and data quality.
2. **Exploratory Data Analysis:** Analyzed sensor distributions, correlations, and degradation trends across engines.
3. **Feature Engineering:** Calculated RUL for training observations using each engine's final operational cycle.
4. **Model Development:** Developed and compared Linear Regression, Random Forest, and XGBoost models.
5. **Model Optimization:** Applied GridSearchCV with GroupKFold to tune model hyperparameters while keeping engine groups separate across validation folds.
6. **Model Evaluation:** Evaluated the selected model using the official NASA test dataset and RUL ground-truth values.
7. **Deployment:** Saved the trained model and integrated it into a Streamlit dashboard for predictions.

## 🤖 Model Development

Three regression algorithms were evaluated:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

XGBoost was selected as the final model based on its performance and suitability for the project.

### Final Model: XGBoost

The model was trained using engine operational settings and sensor measurements, with engine ID excluded from the model features.

### Official NASA Test Performance

The final model was evaluated against the actual RUL values provided in `RUL_FD001.txt`.

| Evaluation Metric | Score |
|---|---:|
| MAE | 17.95 |
| MSE | 631.29 |
| RMSE | 25.13 |
| R² Score | 0.6344 |

**Performance Interpretation:**

- **MAE of 17.95:** The average absolute prediction error is approximately 18 operational cycles.
- **RMSE of 25.13:** Reflects the impact of larger prediction errors.
- **R² of 0.6344:** The model explains approximately 63.44% of the variance in the test RUL values.

## 📊 Streamlit Dashboard

The application provides an interactive interface for uploading engine datasets and monitoring predicted engine health.

### Dashboard Features

- **Dataset Upload:** Supports NASA FD001 CSV and TXT formats.
- **RUL Prediction:** Estimates remaining useful life for each engine.
- **Engine Health Overview:** Categorizes engines into Critical, Warning, and Healthy groups.
- **KPI Monitoring:** Displays total engines, average RUL, lowest RUL, and highest RUL.
- **Interactive Filtering:** View engine details by health category.
- **RUL Distribution:** Visualizes predicted remaining useful life across engines.
- **Engine Status Distribution:** Displays the proportion of engines in each health category.
- **Download Results:** Export prediction results as a CSV file, including the currently selected category.
## 📸 Dashboard Preview

### 1. Dataset Upload

Upload the NASA FD001 dataset to generate engine-level Remaining Useful Life predictions.

![Dashboard Upload](images/dashboard_update.png)

### 2. RUL Overview and Engine Health Monitoring

Monitor engine health through key performance indicators and interactive Critical, Warning, and Healthy engine categories.

![RUL Overview](images/dashboard_overview.png)

### 3. Engine Analytics and Visualizations

Explore predicted RUL distribution, engine health distribution, and detailed engine prediction results.

![Dashboard Analytics](images/dashboard_analytics.png)

### Engine Health Classification

The dashboard uses the following provisional RUL thresholds:

| Predicted RUL | Engine Status |
|---|---|
| 0–30 cycles | Critical |
| 31–80 cycles | Warning |
| Above 80 cycles | Healthy |

*These thresholds are project-defined assumptions and are not validated maintenance decision limits.*

## 📁 Project Structure

```text
Predictive-Maintenance-System/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_failure_prediction.ipynb
│   └── 05_rul_prediction.ipynb
│
├── src/
│   └── predict.py
│
├── models/
│   └── best_xgb_model.pkl
│
├── dashboard/
│   └── app.py
│
├── reports/
├── images/
├── requirements.txt
└── README.md
```

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Predictive-Maintenance-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run dashboard/app.py
```

### 5. Upload a dataset

Upload a NASA FD001 CSV or TXT dataset through the dashboard to generate engine-level RUL predictions.

## ⚠️ Limitations

- The project uses only the FD001 subset of the NASA C-MAPSS dataset.
- The model is trained on simulated engine degradation data.
- Predictions are estimates and should not be treated as exact failure times.
- Engine health thresholds are illustrative and require validation against real maintenance requirements.
- The current implementation supports the NASA FD001 data format rather than arbitrary equipment datasets.

## 🔮 Future Improvements

- Incorporate additional NASA C-MAPSS subsets.
- Explore time-series-based degradation models.
- Improve prediction accuracy through additional feature engineering.
- Add real-time sensor data integration.
- Enhance model monitoring and deployment capabilities.

## 👨‍💻 Author

**Harsha K R**

---

**Disclaimer:** This project is intended for educational and demonstration purposes. Its predictions are not certified for operational aircraft maintenance decisions.