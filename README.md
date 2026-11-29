# 🌌 Planetary Defense Analytics
### Asteroid PHA Classification and Diameter Prediction Using Machine Learning

[![Live App](https://img.shields.io/badge/Streamlit-Live_App-red?logo=streamlit)](https://p2planetary-defense-analytics-tzrks5rcgja9hbrrpbstbg.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.15-blue?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit--learn-orange)](https://scikit-learn.org/)

## 🚀 Project Overview

Planetary Defense Analytics is a Machine Learning project designed to analyze asteroid properties and estimate their potential hazard characteristics.

The project uses NASA asteroid data to develop two predictive models:

1. **PHA Classification:** Predicts whether an asteroid is potentially hazardous (PHA) or not.
2. **Diameter Prediction:** Estimates an asteroid's diameter in kilometers using its physical and orbital characteristics.

The models are integrated into an interactive Streamlit web application.

## 🎯 Project Objectives

- Analyze and preprocess asteroid datasets.
- Perform Exploratory Data Analysis (EDA).
- Engineer and select relevant machine learning features.
- Build a classification model for Potentially Hazardous Asteroids.
- Develop regression models to predict asteroid diameter.
- Evaluate and optimize model performance.
- Deploy the application using Streamlit Community Cloud.

## 📊 Dataset

**Source:** NASA Small-Body Database / PHA Dataset (`pha_dataset.csv`).

- Original dataset: 958,524 rows and 45 columns.
- Classification dataset: 938,603 records.
- Regression dataset: 136,209 records with available diameter values.

The dataset contains asteroid physical and orbital characteristics, including:

- Absolute Magnitude (H)
- Diameter
- Albedo
- Eccentricity (e)
- Semi-major Axis (a)
- Inclination (i)
- Longitude of Ascending Node (om)
- Argument of Perihelion (w)
- Mean Anomaly (ma)
- Orbital Period (per)
- Minimum Orbit Intersection Distance (moid)

## 🧹 Data Preprocessing & Feature Engineering

- Handled missing values using appropriate preprocessing pipelines.
- Removed irrelevant identifiers and target leakage features.
- Analyzed outliers using the IQR method.
- Applied logarithmic transformation to the diameter target using `log1p`.
- Applied cyclic encoding to angular orbital features.
- Used median imputation and feature scaling.
- Applied SMOTE to address class imbalance in classification.

## 🤖 Machine Learning Models

### Case 1: PHA Classification

Algorithms evaluated:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

**Final Model:** Random Forest Classifier with SMOTE.

| Metric | Result |
|---|---:|
| Precision | 0.46 |
| Recall | 0.85 |
| F1 Score | 0.59 |
| ROC-AUC | 0.999 |

The classification dataset is highly imbalanced. Therefore, Recall, Precision and F1 Score are considered more informative than accuracy alone.

### Case 2: Asteroid Diameter Prediction

Algorithms evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

**Final Deployment Model:** Compact Random Forest Regressor.

Selected features:
- Absolute Magnitude (H)
- Albedo
- Semi-major Axis (a)

| Metric | Result |
|---|---:|
| R² Score | 0.91898 |
| RMSE | 2.85889 km |
| MAE | 0.47699 km |

The target variable was log-transformed during training and predictions were converted back to the original diameter scale.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Git & GitHub

## 🌐 Live Application

Try the deployed application:

**[🚀 Open Planetary Defense Analytics](https://p2planetary-defense-analytics-tzrks5rcgja9hbrrpbstbg.streamlit.app/)**

The application allows users to:

- Enter asteroid physical parameters.
- Enter orbital parameters.
- Predict Potentially Hazardous Asteroid (PHA) classification.
- View PHA prediction probability.
- Estimate asteroid diameter in kilometers.

## 📁 Project Structure

```text
Planetary_Defense_App/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    ├── final_classification_model.pkl
    └── final_regression_model.pkl
```

## ⚙️ Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/vijayaragavan42/P2.planetary-defense-analytics.git
```

### 2. Navigate to the project directory

```bash
cd P2.planetary-defense-analytics
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Model Evaluation

Both models were evaluated using appropriate regression and classification metrics.

The final classification model prioritizes identifying potentially hazardous asteroids while considering the class imbalance.

The final regression model provides diameter estimates using selected asteroid features and a logarithmic target transformation.

## ⚠️ Disclaimer

This application is an educational and research-oriented Machine Learning project.

Predictions are estimates generated by trained models and should not be considered official NASA hazard assessments or used as the sole basis for planetary defense decisions.

## 👨‍💻 Author

**Vijayaragavan**

GitHub: [@vijayaragavan42](https://github.com/vijayaragavan42)

---

⭐ If you find this project interesting, consider giving the repository a star!
