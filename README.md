# ❤️ Heart Disease Prediction

A small machine learning project that predicts whether a patient has heart disease from 13 medical measurements, such as age, cholesterol and maximum heart rate.

I built a similar model during my IBM SkillsBuild internship. This repo is a clean, simple rebuild of that idea using a public dataset.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

## 📊 Results

| Model | Test accuracy |
|---|---|
| Logistic Regression | 83.3% |
| **Random Forest** | **86.7%** |

Tested on 60 patients the models had never seen (a 20% hold-out split).

<p>
  <img src="images/confusion_matrix.png" width="45%" alt="Confusion matrix"/>
  <img src="images/feature_importance.png" width="45%" alt="Feature importance"/>
</p>

**What the model learned:** the most useful signals are `thal` (thalassemia test result), `cp` (chest pain type), `thalach` (maximum heart rate) and `oldpeak` (ST depression during exercise). Fasting blood sugar (`fbs`) barely helps.

## 🗂️ Dataset

[UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease): 303 patients. 6 rows with missing values are dropped, leaving 297.
The original target goes from 0 to 4. I turned it into a yes/no label (0 = no disease, 1–4 = disease).

| Column | Meaning |
|---|---|
| age, sex | Age in years, sex (1 = male) |
| cp | Chest pain type (1–4) |
| trestbps | Resting blood pressure |
| chol | Cholesterol |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG result |
| thalach | Maximum heart rate |
| exang | Chest pain during exercise |
| oldpeak, slope | ST depression and slope during exercise |
| ca | Number of major vessels coloured by fluoroscopy |
| thal | Thalassemia test result |

## ▶️ How to run

```bash
pip install -r requirements.txt
python train.py
```

The script prints accuracy and a classification report for each model, and saves the charts in the `images/` folder.

## 🧠 How it works

1. **Load and clean:** read the CSV, drop rows with missing values, and create the yes/no target.
2. **Split:** 80% training, 20% testing, with `stratify` so both parts have the same share of sick patients.
3. **Train:** Logistic Regression (with feature scaling) and a Random Forest with 200 trees.
4. **Evaluate:** accuracy, precision and recall, plus a confusion matrix for the best model.

## 💡 Ideas for next steps
- Cross-validation instead of a single train/test split
- Hyperparameter tuning with `GridSearchCV`
- A small web form (Streamlit) to try the model on new patients

---
*Dataset credit: Janosi, Steinbrunn, Pfisterer & Detrano, UCI Machine Learning Repository (CC BY 4.0). This project is for learning only and is not medical advice.*
