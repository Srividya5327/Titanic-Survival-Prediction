# 🚢 Titanic Survival Prediction

A complete end-to-end Machine Learning project that predicts whether a Titanic passenger survived, based on passenger information.

---

## Project Overview

This project trains and compares five classification algorithms on the Titanic dataset, selects the best-performing model, and exposes predictions through both a CLI script and an interactive Streamlit web application.

---

## Features

- Exploratory Data Analysis with rich visualisations
- Automated data preprocessing (imputation, encoding, scaling)
- Training & comparison of 5 ML models
- Evaluation with Accuracy, Precision, Recall, F1, and Confusion Matrix
- Best model saved automatically
- Interactive CLI predictor
- Streamlit web app with confidence score

---

## Dataset Information

| Column      | Description                          |
|-------------|--------------------------------------|
| PassengerId | Unique passenger identifier          |
| Survived    | Target (0 = No, 1 = Yes)             |
| Pclass      | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| Name        | Passenger name                       |
| Sex         | Gender                               |
| Age         | Age in years                         |
| SibSp       | # of siblings / spouses aboard       |
| Parch       | # of parents / children aboard       |
| Ticket      | Ticket number                        |
| Fare        | Passenger fare                       |
| Cabin       | Cabin number                         |
| Embarked    | Port of embarkation (C / Q / S)      |

---

## Technologies Used

- **Python 3.8+**
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- streamlit
- joblib

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd Titanic-Survival-Prediction

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to Run

### Train the model
```bash
python src/train_model.py
```
Trains all five models, prints evaluation metrics, and saves the best model to `models/titanic_model.pkl`.

### Predict from CLI
```bash
python src/predict.py
```
Prompts for passenger details and prints the survival prediction with confidence.

### Launch the web app
```bash
streamlit run app.py
```
Opens an interactive browser UI at `http://localhost:8501`.

---

## Project Structure

```
Titanic-Survival-Prediction/
├── data/
│   └── titanic.csv              # Dataset
├── models/
│   └── titanic_model.pkl        # Saved best model (generated)
├── notebooks/
│   └── titanic_analysis.ipynb   # EDA notebook
├── src/
│   ├── utils.py                 # Shared helpers
│   ├── data_preprocessing.py    # Cleaning & feature engineering
│   ├── train_model.py           # Model training & evaluation
│   └── predict.py               # CLI prediction script
├── app.py                       # Streamlit web application
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Sample Output

```
══ Model Comparison ══════════════════════════════
                    Accuracy  Precision  Recall      F1
Random Forest         0.8212     0.8100  0.7800  0.7947
Logistic Regression   0.8045     0.7923  0.7612  0.7764
SVM                   0.7989     0.7856  0.7534  0.7692
Decision Tree         0.7821     0.7700  0.7400  0.7547
KNN                   0.7654     0.7512  0.7234  0.7370

🏆  Best model: Random Forest  (F1 = 0.7947)
Model saved → models/titanic_model.pkl
```

---

## Future Improvements

- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV
- Feature engineering (title extraction from Name, family size)
- Cross-validation for more robust evaluation
- SHAP values for model explainability
- Docker containerisation for deployment
- CI/CD pipeline with GitHub Actions
