# Academic Risk Prediction using Machine Learning

## 🎯 Problem Statement

Student dropout is a major concern for educational institutions.
The objective of this project is to build a machine learning model that can predict early dropout risk so that institutions can intervene in time.

Instead of relying on final grades (which are available too late), this model focuses on behavioral, demographic, and academic environment factors to enable early detection.

## 📊 Dataset Overview

- Total samples: 649 students
- Target variable: Dropped_Out (True / False)
- Class distribution:
    - ~85% Non-Dropout
    - ~15% Dropout

The dataset contains demographic, academic, and behavioral attributes such as:
- Study time
- Absences
- Family support
- Alcohol consumption
- Travel time
etc.

To ensure early risk prediction, the following columns were removed:
- Grade_1
- Grade_2
- Final_Grade

## ⚙️ Project Workflow
1. Data loading and preprocessing
2. Removal of grade-based leakage features
3. One-hot encoding of categorical variables
4. Stratified train-test split (80-20)
5. Feature scaling using StandardScaler
6. Logistic Regression modeling
7. Handling class imbalance using class_weight="balanced"
8. Evaluation using Accuracy, Confusion Matrix, and Classification Report

## ⚠️ Handling Class Imbalance
Since the dataset is moderately imbalanced (85–15), a baseline logistic regression model achieved high accuracy (~84%) but very low recall (~15%) for dropout students.

To address this:
- class_weight="balanced" was used.
- This improved dropout recall to ~60%, making the model more suitable for early intervention systems.
Although overall accuracy decreased slightly (~77%), recall improvement was prioritized because missing at-risk students is more harmful than flagging safe students.

## 📈 Model Performance (Balanced Logistic Regression)
- Accuracy: ~77%
- Dropout Recall: ~60%
- Improved detection of minority class

## 🧠 Key Insights
- Accuracy alone is misleading in imbalanced datasets.
- Recall is more important for early risk detection.
- Model decisions should align with real-world constraints.
- Class weighting significantly improves minority detection.

## 🚀 How to Run
1. Clone the repository
2. Install required packages:
` pip install -r requirements.txt `
3. Run:
` python model.py `

## 🛠 Tech Stack
1. Python
2. Pandas
3. NumPy
4. Scikit-learn

## 💡 Future Improvements
- Threshold tuning for precision-recall tradeoff
- Cross-validation
- Trying tree-based models (Random Forest)
- ROC curve analysis