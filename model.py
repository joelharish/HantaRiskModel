import pandas as pd
import numpy as np
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    average_precision_score,
)
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# 1. Load raw case data
# ============================================================
print("=" * 60)
print("  Hantavirus Risk Model - Training Pipeline")
print("=" * 60)

DATA_FILE = "global_hantavirus_surveillance_dataset_2026.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_FILE)
print(f"\n[1] Loaded {len(df)} records from '{DATA_FILE}'")
print(f"    Columns: {df.columns.tolist()}")

# ============================================================
# 2. Parse date and create temporal features
# ============================================================
df["report_date"] = pd.to_datetime(df["report_date"], dayfirst=True)
df["year"] = df["report_date"].dt.year
df["month"] = df["report_date"].dt.month
df["week"] = df["report_date"].dt.isocalendar().week.astype(int)
df["day_of_week"] = df["report_date"].dt.dayofweek

print(f"[2] Date range: {df['report_date'].min().date()} to {df['report_date'].max().date()}")

# ============================================================
# 3. Define target variable
# ============================================================
# Predict HOSPITALIZATION risk per case (binary classification)
# This is more meaningful than outbreak detection when each
# region-week has very few cases (sparse data).
df["target"] = (df["hospitalization"] == "Yes").astype(int)

print(f"[3] Target: hospitalization risk")
print(f"    Class 0 (No):  {(df['target'] == 0).sum()} ({(df['target'] == 0).mean():.1%})")
print(f"    Class 1 (Yes): {(df['target'] == 1).sum()} ({(df['target'] == 1).mean():.1%})")

# ============================================================
# 4. Feature engineering
# ============================================================
print("[4] Engineering features...")

# --- 4a. Encode categorical columns ---
le_country = LabelEncoder()
le_region = LabelEncoder()
le_strain = LabelEncoder()
le_transmission = LabelEncoder()
le_exposure = LabelEncoder()
le_gender = LabelEncoder()

df["country_code"] = le_country.fit_transform(df["country"])
df["region_code"] = le_region.fit_transform(df["region"])
df["strain_code"] = le_strain.fit_transform(df["virus_strain"])
df["transmission_code"] = le_transmission.fit_transform(df["transmission_type"])
df["exposure_code"] = le_exposure.fit_transform(df["exposure_source"])
df["gender_code"] = le_gender.fit_transform(df["gender"])

# --- 4b. Parse symptoms into binary indicators ---
all_symptoms = set()
for symptom_str in df["symptoms"].dropna():
    for s in symptom_str.split(","):
        all_symptoms.add(s.strip())

symptom_cols = []
for symptom in sorted(all_symptoms):
    col_name = f"symptom_{symptom.lower().replace(' ', '_')}"
    df[col_name] = df["symptoms"].fillna("").str.contains(symptom, case=False).astype(int)
    symptom_cols.append(col_name)

print(f"    Symptom indicators ({len(symptom_cols)}): {symptom_cols}")

# --- 4c. Derived features ---
df["symptom_count"] = df[symptom_cols].sum(axis=1)
df["fatality_flag"] = (df["fatality"] == "Yes").astype(int)

# ============================================================
# 5. Prepare feature matrix
# ============================================================
print("[5] Preparing feature matrix...")

# Environmental / demographic features from the actual dataset
env_cols = [
    "temperature_celsius",
    "humidity_percent",
    "rodent_presence_index",
    "population_density",
    "air_quality_index",
]

feature_cols = (
    # Categorical (encoded)
    ["country_code", "region_code", "strain_code", "transmission_code",
     "exposure_code", "gender_code"]
    # Temporal
    + ["year", "month", "week", "day_of_week"]
    # Patient
    + ["patient_age", "recovery_days", "quarantine_days", "symptom_count"]
    # Environmental
    + env_cols
    # Symptom indicators
    + symptom_cols
)

X = df[feature_cols].copy()
y = df["target"].copy()

# Impute missing values
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

# Identify categorical vs numeric features for scaling
cat_features = [
    "country_code", "region_code", "strain_code",
    "transmission_code", "exposure_code", "gender_code",
]
num_features = [c for c in feature_cols if c not in cat_features]

scaler = StandardScaler()
X[num_features] = scaler.fit_transform(X[num_features])

print(f"    Feature matrix shape: {X.shape}")
print(f"    Total features: {len(feature_cols)}")

# ============================================================
# 6. Time-aware train/test split
# ============================================================
print("[6] Splitting data chronologically...")

# Sort by report date for time-aware split
df_sorted = df.sort_values("report_date").reset_index(drop=True)
sort_indices = df["report_date"].argsort().values

X_sorted = X.values[sort_indices]
y_sorted = y.values[sort_indices]

split_idx = int(0.8 * len(df_sorted))
X_train, X_test = X_sorted[:split_idx], X_sorted[split_idx:]
y_train, y_test = y_sorted[:split_idx], y_sorted[split_idx:]

print(f"    Train: {len(X_train)} samples | Test: {len(X_test)} samples")
print(f"    Train positive rate: {y_train.mean():.2%}")
print(f"    Test  positive rate: {y_test.mean():.2%}")

# ============================================================
# 7. Train models
# ============================================================
print("[7] Training models...")

# --- Model A: Random Forest ---
print("    Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
rf.fit(X_train, y_train)

# --- Model B: Gradient Boosting ---
print("    Training Gradient Boosting...")
gb = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
)
gb.fit(X_train, y_train)

# ============================================================
# 8. Evaluate both models
# ============================================================
print("\n" + "=" * 60)
print("  MODEL EVALUATION")
print("=" * 60)

models = {"Random Forest": rf, "Gradient Boosting": gb}
best_model = None
best_auc = -1

for name, model in models.items():
    print(f"\n  --- {name} ---")
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_prob > 0.5).astype(int)

    unique_classes = np.unique(y_test)
    if len(unique_classes) >= 2:
        roc_auc = roc_auc_score(y_test, y_pred_prob)
        avg_prec = average_precision_score(y_test, y_pred_prob)
        print(f"  ROC-AUC:          {roc_auc:.4f}")
        print(f"  Avg Precision:    {avg_prec:.4f}")
        if roc_auc > best_auc:
            best_auc = roc_auc
            best_model = (name, model)
    else:
        print(f"  WARNING: Only class {unique_classes[0]} in test set. AUC undefined.")
        if best_model is None:
            best_model = (name, model)

    cm = confusion_matrix(y_test, y_pred)
    if cm.shape == (2, 2):
        print(f"  Confusion Matrix:")
        print(f"    TN={cm[0][0]:>5d}  FP={cm[0][1]:>5d}")
        print(f"    FN={cm[1][0]:>5d}  TP={cm[1][1]:>5d}")

    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

# ============================================================
# 9. Feature importance (best model)
# ============================================================
print("=" * 60)
print(f"  BEST MODEL: {best_model[0]} (ROC-AUC: {best_auc:.4f})")
print("=" * 60)

selected_model = best_model[1]
importances = selected_model.feature_importances_
feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)

print("\n  Top 15 Feature Importances:")
for i, (feat, imp) in enumerate(feat_imp[:15], 1):
    bar = "#" * int(imp * 100)
    print(f"    {i:2d}. {feat:<30s} {imp:.4f}  {bar}")

# ============================================================
# 10. Save artifacts for Flask app
# ============================================================
print(f"\n[10] Saving model artifacts to '{MODEL_DIR}/'...")

joblib.dump(selected_model, os.path.join(MODEL_DIR, "hanta_risk_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(imputer, os.path.join(MODEL_DIR, "imputer.pkl"))
joblib.dump(le_country, os.path.join(MODEL_DIR, "country_encoder.pkl"))
joblib.dump(le_region, os.path.join(MODEL_DIR, "region_encoder.pkl"))
joblib.dump(le_strain, os.path.join(MODEL_DIR, "strain_encoder.pkl"))
joblib.dump(le_transmission, os.path.join(MODEL_DIR, "transmission_encoder.pkl"))
joblib.dump(le_exposure, os.path.join(MODEL_DIR, "exposure_encoder.pkl"))
joblib.dump(le_gender, os.path.join(MODEL_DIR, "gender_encoder.pkl"))

feature_info = {
    "feature_cols": feature_cols,
    "num_features": num_features,
    "cat_features": cat_features,
    "symptom_cols": symptom_cols,
    "env_cols": env_cols,
    "best_model_name": best_model[0],
    "best_roc_auc": best_auc,
}
joblib.dump(feature_info, os.path.join(MODEL_DIR, "feature_info.pkl"))

print("    Saved artifacts:")
for f in sorted(os.listdir(MODEL_DIR)):
    fpath = os.path.join(MODEL_DIR, f)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"      {f:<35s} ({size_kb:.1f} KB)")

print("\n" + "=" * 60)
print("  Pipeline complete!")
print("=" * 60)