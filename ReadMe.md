# Silica Purity Prediction App

## Overview

This application predicts **final silica purity (SiO₂ wt%)** based on key process parameters in silica extraction and treatment.

The model was developed using machine learning techniques with a focus on:

* Eliminating data leakage
* Using only **process-controllable variables**
* Ensuring **real-world deployability**

---

## Model Inputs

The model uses the following features:

* Calcination Temperature (°C)
* Calcination Time (hours)
* Calcination Atmosphere
* Acid Type
* Acid Concentration (M)
* Leaching Duration (minutes)

---

## Model Type

* Algorithm: XGBoost Regressor
* Pipeline: Scikit-learn Pipeline with preprocessing
* Performance:

  * R² ≈ 0.80
  * MAE ≈ 3.9
  * RMSE ≈ 6.4

---

## Features

* Single prediction interface
* Batch prediction via CSV upload
* Downloadable results
* Clean and professional UI
* Input validation

---

## Installation

1. Clone or download the project

2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the App

```bash
streamlit run app.py
```

---

## File Structure

```
project/
│
├── app.py
├── best_simple_xgb.pkl
├── requirements.txt
└── README.md
```

---

## CSV Format for Batch Prediction

Your CSV file must contain the following columns:

```csv
Calcination Temp (°C),Calcination Time (h),Calcination Atmosphere,Acid Type,Acid Concentration (M),Leaching Duration (min)
```

Example:

```csv
700,2,Air,HCl,1.5,60
800,1.5,Nitrogen,Citric acid,2.0,45
```

---

## Important Notes

* The model only uses **pre-process variables** to avoid leakage
* Results are predictive estimates, not exact measurements
* Accuracy depends on how similar new inputs are to training data

---

## Deployment Notes

This app can be deployed on:

* Streamlit Cloud
* AWS / EC2
* Docker container
* Local server

---

## Author

Machine Learning Engineer — Focused on building production-ready AI systems and real-world predictive models.

---

## Future Improvements

* Domain-specific feature engineering
* Model uncertainty estimation
* API integration (FastAPI)
* Real-time industrial deployment

---
