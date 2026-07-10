# 🩺 CKD Detection ML Project

> **Chronic Kidney Disease (CKD) Detection using Machine Learning with an AI-powered Web Interface**

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Features Used](#-features-used)
- [Project Workflow](#-project-workflow)
- [Tech Stack](#-tech-stack)
- [Model Performance](#-model-performance)
- [Web Application](#-web-application)
- [How to Run](#-how-to-run)
- [File Structure](#-file-structure)
- [Dependencies](#-dependencies)

---

## 🔍 Overview

This project builds a **Machine Learning pipeline** to detect **Chronic Kidney Disease (CKD)** using patient clinical data. The trained model is deployed as an interactive **Flask web application** with an integrated **Gemini AI** assistant that provides personalized health advice based on the prediction result.

The system classifies patients into two categories:
- ✅ **CKD** — Patient likely has Chronic Kidney Disease
- ✅ **Not CKD** — Patient likely does NOT have Chronic Kidney Disease

---

## 📊 Dataset

- **Source:** `kidney_disease.csv` (UCI Chronic Kidney Disease Dataset)
- **Total Records:** 400 patients
- **Original Features:** 26 columns
- **Class Distribution (before balancing):**
  | Class | Count |
  |-------|-------|
  | CKD | 250 |
  | Not CKD | 150 |

---

## 🏷️ Features Used

After feature selection, **12 columns** were retained (11 input features + 1 target):

| Column | Full Name | Type | Description |
|--------|-----------|------|-------------|
| `age` | Age | Numerical | Patient age in years (2–90) |
| `bp` | Blood Pressure | Numerical | Blood pressure in mm/Hg (50–180) |
| `sg` | Specific Gravity | Numerical | Urine specific gravity (1.005–1.025) |
| `al` | Albumin | Numerical | Albumin level (0–5) |
| `hemo` | Hemoglobin | Numerical | Hemoglobin in g/dL (3.1–17.8) |
| `sc` | Serum Creatinine | Numerical | Serum creatinine in mg/dL (0.4–76) |
| `htn` | Hypertension | Categorical | Yes / No |
| `dm` | Diabetes Mellitus | Categorical | Yes / No |
| `cad` | Coronary Artery Disease | Categorical | Yes / No |
| `appet` | Appetite | Categorical | Good / Poor |
| `pc` | Pus Cell | Categorical | Normal / Abnormal |
| `classification` | **Target** | Binary | CKD (1) / Not CKD (0) |

---

## 🔄 Project Workflow

### 1. 📥 Load Dataset
- Dataset loaded from Google Drive via `pd.read_csv()`
- Initial exploration with `df.head()`, `df.info()`, `df.shape`

### 2. 🧹 Data Cleaning & Preprocessing

**String Cleanup:**
- Stripped whitespace and tab characters from object columns (e.g., `dm` had `\tyes` entries)

**Missing Value Treatment:**

| Column | Strategy |
|--------|----------|
| `age`, `bp`, `hemo`, `sc` | Filled with **median** (numerical) |
| `sg`, `al` | Filled with **mode** (discrete numeric) |
| `htn`, `dm`, `cad`, `appet`, `pc` | Filled with **mode** (categorical) |

*Result: All 12 columns → 0 missing values*

### 3. 🔢 Encoding (Label Encoding)

Categorical columns were manually mapped to integers:

| Column | Mapping |
|--------|---------|
| `htn`, `dm`, `cad` | `yes` → 1, `no` → 0 |
| `appet` | `good` → 1, `poor` → 0 |
| `pc` | `normal` → 1, `abnormal` → 0 |
| `classification` | `ckd` → 1, `notckd` → 0 |

### 4. 📏 Normalization (MinMax Scaling)

Continuous numerical features were scaled to `[0, 1]` using `MinMaxScaler`:
- `age`, `bp`, `sg`, `al`, `hemo`, `sc`

### 5. ⚖️ Data Balancing (SMOTE)

The dataset had class imbalance (250 CKD vs 150 Not CKD). **SMOTE** (Synthetic Minority Over-sampling Technique) was applied to create a balanced dataset:

| Class | Before SMOTE | After SMOTE |
|-------|-------------|------------|
| CKD (1) | 250 | 250 |
| Not CKD (0) | 150 | **250** |

### 6. ✂️ Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42
)
```

| Set | Size |
|-----|------|
| Training | 400 samples (80%) |
| Testing | 100 samples (20%) |

### 7. 🤖 Model Training

A **Decision Tree Classifier** was trained on the balanced training data:

```python
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
```

### 8. 💾 Model Saving

The trained model and scaler were serialized with `pickle` for production use:

```python
import pickle
pickle.dump(scaler, open("models/scaler.pkl", 'wb'))
pickle.dump(model_gbc, open("models/model_gbc.pkl", 'wb'))
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.11 |
| **Data Manipulation** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn |
| **Balancing** | imbalanced-learn (SMOTE) |
| **Model Persistence** | Pickle, Joblib |
| **Web Framework** | Flask |
| **AI Integration** | Google Gemini (`gemini-1.5-flash`) |
| **Deployment** | Pyngrok (Ngrok tunneling) |
| **Environment** | Google Colab |

---

## 📈 Model Performance

**Model:** Decision Tree Classifier
**Test Accuracy: `98%`**

### Classification Report

```
               precision    recall  f1-score   support

           0       0.96      1.00      0.98        54
           1       1.00      0.96      0.98        46

    accuracy                           0.98       100
   macro avg       0.98      0.98      0.98       100
weighted avg       0.98      0.98      0.98       100
```

### Confusion Matrix

```
 [[54  0]
  [ 2 44]]
```

| | Predicted Not CKD | Predicted CKD |
|---|---|---|
| **Actual Not CKD** | 54 (TN) | 0 (FP) |
| **Actual CKD** | 2 (FN) | 44 (TP) |

---

## 🌐 Web Application

The project includes a full **Flask web application** exposed via **Ngrok** for public access.

### Features:
- 🖥️ **Interactive HTML Form** — Users input 11 clinical features
- 🔮 **Real-time Prediction** — Model returns CKD / Not CKD result
- 🤖 **AI Health Advice** — Gemini AI generates personalized health tips based on the prediction
- 🔄 **Refresh Button** — Clears the form for a new entry
- 📱 **Responsive Design** — Mobile-friendly layout

### Input Fields on Web UI

| Field | Input Type |
|-------|-----------|
| Age | Number |
| Blood Pressure | Number |
| Specific Gravity | Number |
| Albumin | Number |
| Hemoglobin | Number |
| Serum Creatinine | Number |
| Hypertension | Dropdown (Yes/No) |
| Diabetes Mellitus | Dropdown (Yes/No) |
| Coronary Artery Disease | Dropdown (Yes/No) |
| Appetite | Dropdown (Good/Poor) |
| Pus Cell | Dropdown (Normal/Abnormal) |

### API Endpoint

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Serves the HTML prediction form |
| `POST` | `/predict` | Accepts JSON, returns prediction + AI advice |

### Sample API Request

```json
{
  "age": "45",
  "bp": "80",
  "sg": "1.020",
  "al": "1",
  "hemo": "15.4",
  "sc": "1.2",
  "htn": "yes",
  "dm": "no",
  "cad": "no",
  "appet": "good",
  "pc": "normal"
}
```

### Sample API Response

```json
{
  "message": "✅ Patient likely has Chronic Kidney Disease.",
  "advice": "Here are 5 practical tips for managing CKD..."
}
```

---

## 🚀 How to Run

### Prerequisites

```bash
pip install pandas numpy scikit-learn imbalanced-learn flask pyngrok google-generativeai joblib
```

### Steps

1. **Open the notebook** in Google Colab:
   - Upload `CKD_Detection_ML_Project.ipynb` to Google Colab
   - Upload `kidney_disease.csv` to your Google Drive at `MyDrive/kidney_disease.csv`

2. **Run all cells** in order:
   - Cell 1: Import libraries
   - Cell 2: Load dataset
   - Cells 3–10: Data preprocessing pipeline
   - Cell 11: SMOTE balancing
   - Cell 12: Train-test split
   - Cell 13: Train model & evaluate
   - Cell 14: Save model with pickle

3. **Setup Ngrok & Gemini:**
   - Get your Ngrok token from [ngrok.com](https://ngrok.com)
   - Get your Gemini API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Paste them into the respective placeholders in the notebook

4. **Start the Flask Server:**
   - Run the final Flask cell
   - A **Public URL** will be printed — open it in any browser

```
Public URL: https://xxxx-xx-xxx-xxx-xxx.ngrok-free.app
```

---

## 📁 File Structure

```
ML/
│
├── CKD_Detection_ML_Project.ipynb   # Main Jupyter notebook (full pipeline + web app)
├── README.md                        # Project documentation (this file)
│
└── models/  (generated after running notebook)
    ├── scaler.pkl                   # Saved MinMaxScaler
    └── model_gbc.pkl                # Saved trained model
```

---

## 📦 Dependencies

```
pandas
numpy
scikit-learn
imbalanced-learn
flask
pyngrok
google-generativeai
joblib
pickle
```

Install all at once:

```bash
pip install pandas numpy scikit-learn imbalanced-learn flask pyngrok google-generativeai joblib
```

---

## ⚠️ Notes

- The dataset is loaded from **Google Drive** — ensure the path `/content/drive/MyDrive/kidney_disease.csv` is correct before running
- The **Gemini API key** and **Ngrok auth token** must be replaced with valid values before deployment
- This project was built and tested on **Google Colab** with Python 3.11
- The Flask server runs in **development mode** — for production, use a WSGI server like `gunicorn`

---

## 👤 Author

This project was developed as a **Machine Learning** course project demonstrating an end-to-end healthcare ML pipeline — from raw data preprocessing to a live AI-powered web application.

---

*Built with ❤️ using Python, Scikit-learn, Flask, and Google Gemini AI*
