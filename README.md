# 🛡️ Credit Card Fraud Detection System

An interactive machine learning web application for real-time credit card transaction risk scoring, batch CSV fraud screening, and multi-classifier performance benchmarking.

## ✨ Features

- **Single Transaction Risk Scoring:** Inspect individual transactions using quick legitimate/fraud presets or custom inputs across `Time`, `Amount`, and PCA-transformed features (`V1–V28`), with an adjustable probability alert threshold.
- **Batch CSV Screening:** Upload multi-row transaction CSV files to score transactions in bulk, inspect fraud rates, and export flagged results.
- **Multi-Model Benchmarking:** Compare **Decision Tree**, **K-Nearest Neighbors (KNN)**, **Logistic Regression**, and **Support Vector Machine (SVM)** across Accuracy, Precision, Recall, F1-Score, ROC-AUC, and interactive confusion matrices.
- **Exploratory Notebooks:** Includes Jupyter notebooks in `Code/` detailing model experimentation and evaluation.

## 🛠️ Tech Stack

- **Frontend & Dashboard:** Streamlit, Plotly
- **Machine Learning & Data:** scikit-learn, pandas, NumPy, joblib
- **Language:** Python 3.10+

## 🚀 Running Locally

### 1. Clone the Repository

```bash
git clone https://github.com/ANSHUL3199/Credit-Card-Fraud-Detection-Using-ML.git
cd Credit-Card-Fraud-Detection-Using-ML
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train Models & Generate Artifacts (Optional)

Pre-trained artifacts are already included in the repository, so this step is optional.

```bash
python train_model.py
```

### 4. Launch the Streamlit App

```bash
streamlit run app.py
```

## 📂 Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py                     # Streamlit interactive web application
├── train_model.py             # Model training, evaluation & artifact generator
├── fraud_model.joblib         # Serialized scaler & trained classifiers
├── model_metrics.json         # Evaluation metrics & sample demo payloads
├── sample_transactions.csv   # Sample 50-row CSV for batch scoring tests
├── requirements.txt           # Python dependencies
│
└── Code/                      # Jupyter notebooks for classifier experiments
```
