import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score

from catboost import CatBoostClassifier

# ===============================
# 1. Load Data
# ===============================
train_df = pd.read_csv("/home/harpuneet/Desktop/Parallel/test (1).csv")
test_df = pd.read_csv("/home/harpuneet/Desktop/Parallel/train (1).csv")

train_df.columns = train_df.columns.str.strip()
test_df.columns = test_df.columns.str.strip()

TARGET_COL = "target"

# ===============================
# 2. Split Features / Target
# ===============================
X = train_df.drop(columns=[TARGET_COL], errors="ignore")
y = train_df[TARGET_COL]

if "id" in X.columns:
    X = X.drop(columns=["id"])

# ===============================
# 3. Encode Target (5–11 → 0–N)
# ===============================
classes = sorted(y.unique())
target_map = {cls: i for i, cls in enumerate(classes)}
inverse_target_map = {i: cls for cls, i in target_map.items()}
y_encoded = y.map(target_map)

print("Target mapping:", target_map)

# ===============================
# 4. Feature Types
# ===============================
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

# ===============================
# 5. Train / Validation Split
# ===============================
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ===============================
# 6. Random Forest Pipeline
# ===============================
num_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

cat_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("num", num_tf, num_cols),
    ("cat", cat_tf, cat_cols)
])

rf = RandomForestClassifier(
    n_estimators=800,
    max_depth=25,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_pipeline = Pipeline([
    ("prep", preprocessor),
    ("rf", rf)
])

# ===============================
# 7. CatBoost Model
# ===============================
cat_features_idx = [X.columns.get_loc(col) for col in cat_cols]

cb = CatBoostClassifier(
    iterations=2000,
    depth=8,
    learning_rate=0.05,
    loss_function="MultiClass",
    eval_metric="Accuracy",
    cat_features=cat_features_idx,
    verbose=0,
    random_seed=42
)

# ===============================
# 8. ENSEMBLE (Soft Voting)
# ===============================
ensemble = VotingClassifier(
    estimators=[
        ("rf", rf_pipeline),
        ("cb", cb)
    ],
    voting="soft",
    n_jobs=-1
)

# ===============================
# 9. Train
# ===============================
ensemble.fit(X_train, y_train)

# ===============================
# 10. Validation Accuracy
# ===============================
val_preds = ensemble.predict(X_val)
val_accuracy = accuracy_score(y_val, val_preds)

print(f"\n🔥 ENSEMBLE Validation Accuracy: {val_accuracy:.4f}")

# ===============================
# 11. Prepare Test Data
# ===============================
X_test = test_df.copy()

if "id" in X_test.columns:
    test_ids = X_test["id"]
    X_test = X_test.drop(columns=["id"])
else:
    test_ids = np.arange(1, len(X_test) + 1)

# ===============================
# 12. Predict Test
# ===============================
test_preds_enc = ensemble.predict(X_test)
test_preds = [inverse_target_map[p] for p in test_preds_enc]

# ===============================
# 13. Submission
# ===============================
submission = pd.DataFrame({
    "id": test_ids,
    "target": test_preds
})

submission.to_csv("submission.csv", index=False)

print("\n✅ submission.csv created")
print(submission.head())