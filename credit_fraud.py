import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load data
train = pd.read_csv("fraudTrain.csv")
test = pd.read_csv("fraudTest.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nFraud count in train (0 = legit, 1 = fraud):")
print(train["is_fraud"].value_counts())


# 2. Feature engineering
def prepare(df):
    df = df.copy()
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["age"] = (df["trans_date_trans_time"] - df["dob"]).dt.days // 365
    df["gender"] = (df["gender"] == "M").astype(int)
    features = ["amt", "gender", "city_pop", "lat", "long",
                "merch_lat", "merch_long", "hour", "age", "category"]
    return df[features], df["is_fraud"]


X_train, y_train = prepare(train)
X_test, y_test = prepare(test)

# category ko numbers me badlo (one-hot)
X_train = pd.get_dummies(X_train, columns=["category"])
X_test = pd.get_dummies(X_test, columns=["category"])
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 3. Scaling (Logistic Regression ke liye)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Logistic Regression
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)

print("\n===== Logistic Regression =====")
print(confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred, digits=3))

# 5. Random Forest
print("Training Random Forest (1-3 minute lag sakte hain)...")
rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("\n===== Random Forest =====")
print(confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred, digits=3))
