# 🚢 Titanic – Machine Learning from Disaster

## 📌 Project Overview
This project predicts whether a passenger survived the Titanic disaster using supervised machine learning techniques. The dataset is provided by Kaggle and includes passenger information such as age, gender, ticket class, and fare.

## 🎯 Objective
To build a classification model that predicts survival (1) or non-survival (0) based on passenger features.

## 📂 Dataset
- train.csv – Training dataset with labels
- test.csv – Test dataset without labels

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 🔍 Machine Learning Algorithm
- Random Forest Classifier

## ⚙️ Steps Followed
1. Data loading
2. Data preprocessing
3. Handling missing values
4. Encoding categorical variables
5. Feature selection
6. Model training
7. Model evaluation
8. Prediction on test data

## 📈 Model Accuracy
The model achieves an accuracy of approximately **80–85%** on validation data.

## 📤 Output
The final predictions are stored in `submission.csv`, which can be uploaded to Kaggle.

## 📌 How to Run
```bash
pip install -r requirements.txt
python titanic_ml.py
