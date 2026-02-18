# ❤️ Heart Disease Prediction App

This project is an end-to-end Machine Learning solution designed to predict the risk of cardiovascular disease based on clinical parameters. As a student of **Physical Sciences** and **Data Science (UBA)**, I developed this tool to bridge the gap between statistical modeling and practical web deployment.

## 🖥️ Application Interface
The application features a clean, user-friendly web interface built with **Flask**. Users can input clinical data, and the model provides an instant prediction.

![Application Preview](screenshots/app_preview.png)
*Interface: Input clinical features to get a real-time risk assessment.*

---

## ⚙️ How it Works

### 1. Data Processing & Pipeline
The core of the program uses a **Scikit-Learn Pipeline**. This ensures that the data follows a strict transformation path before reaching the model:
* **Numerical Features:** Scaled using `StandardScaler` (Age, RestingBP, Cholesterol, etc.).
* **Categorical Features:** Processed via `OneHotEncoder` (Sex, ChestPainType, RestingECG, etc.).

### 2. The Model: Logistic Regression + Custom Threshold
Instead of using the default 0.5 probability, I implemented a **custom threshold of 0.35**. 
> **Scientific Rationale:** In medical diagnostics, a **False Negative** (missing a sick patient) is much more dangerous than a **False Positive**. By lowering the threshold to 0.35, we prioritize **Recall**, ensuring the model is more sensitive to potential heart disease cases.

### 3. Analysis Tools
The project includes Exploratory Data Analysis (EDA) where correlations and distributions were studied to select the best predictors.

![Analysis Preview](screenshots/ecg_analysis.png)
*ECG Analysis: Correlation matrix and feature distribution studied during EDA.*

---

## 📂 Project Structure
* `app.py`: Main Flask application.
* `src/`: Backend logic for training and prediction.
* `models/`: Serialized `.joblib` pipelines.
* `notebooks/`: Detailed EDA and model tuning.
* `static/ & templates/`: Frontend assets (CSS and HTML).
* `screenshots/`: Images used in this documentation.

## 🚀 Quick Start
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`.
3. Run the app: `python app.py`.
4. Open `http://127.0.0.1:5000` in your browser.

---
**Developed by Nahuel Goitea**
*Physics & Data Science Student @ UBA*