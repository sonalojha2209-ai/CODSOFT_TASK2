# CODSOFT Task 2: Credit Card Fraud Detection

## Objective
Detect fraudulent credit card transactions using Machine Learning.

## Dataset
fraudTrain.csv (12.97 lakh rows) and fraudTest.csv (5.55 lakh rows).
Fraud is only about 0.58% of transactions, so the data is highly imbalanced.
(Dataset files are not uploaded here because of GitHub's file size limit.)

## Approach
1. Loaded train and test data
2. Feature engineering: transaction hour, customer age, gender, amount, location, category
3. One-hot encoding for category, StandardScaler for Logistic Regression
4. Handled imbalance using class_weight
5. Trained Logistic Regression and Random Forest
6. Evaluated using precision, recall and F1 (accuracy alone is misleading here)

## Results (fraud class)

| Model | Precision | Recall | F1-score | Accuracy |
|-------|-----------|--------|----------|----------|
| Logistic Regression | 0.023 | 0.741 | 0.045 | 0.878 |
| Random Forest | 0.360 | 0.910 | 0.516 | 0.993 |

## Conclusion
Random Forest performed best. It caught 91% of real frauds with far fewer
false alarms than Logistic Regression.

## How to run
pip install pandas scikit-learn
python credit_fraud.py
