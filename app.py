# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# ============================================================
# Load model artifacts (must match what model.py saved)
# ============================================================
MODEL_DIR = "model"

model = joblib.load(os.path.join(MODEL_DIR, "hanta_risk_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
imputer = joblib.load(os.path.join(MODEL_DIR, "imputer.pkl"))
feature_info = joblib.load(os.path.join(MODEL_DIR, "feature_info.pkl"))

# Load all encoders
country_encoder = joblib.load(os.path.join(MODEL_DIR, "country_encoder.pkl"))
region_encoder = joblib.load(os.path.join(MODEL_DIR, "region_encoder.pkl"))
strain_encoder = joblib.load(os.path.join(MODEL_DIR, "strain_encoder.pkl"))
transmission_encoder = joblib.load(os.path.join(MODEL_DIR, "transmission_encoder.pkl"))
exposure_encoder = joblib.load(os.path.join(MODEL_DIR, "exposure_encoder.pkl"))
gender_encoder = joblib.load(os.path.join(MODEL_DIR, "gender_encoder.pkl"))

# Unpack feature metadata
feature_cols = feature_info["feature_cols"]
num_features = feature_info["num_features"]
cat_features = feature_info["cat_features"]
symptom_cols = feature_info["symptom_cols"]
env_cols = feature_info["env_cols"]

# Known symptom list (matches training)
KNOWN_SYMPTOMS = [
    "Chills", "Cough", "Fatigue", "Fever", "Headache",
    "Muscle Pain", "Nausea", "Shortness Of Breath", "Vomiting",
]


@app.route("/")
def index():
    """Render the prediction form with dropdown options from training data."""
    return render_template(
        "index.html",
        countries=sorted(country_encoder.classes_.tolist()),
        regions=sorted(region_encoder.classes_.tolist()),
        strains=sorted(strain_encoder.classes_.tolist()),
        transmissions=sorted(transmission_encoder.classes_.tolist()),
        exposures=sorted(exposure_encoder.classes_.tolist()),
        genders=sorted(gender_encoder.classes_.tolist()),
        symptoms=KNOWN_SYMPTOMS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Process form, build feature vector matching training pipeline, and predict."""
    try:
        # --- Collect form inputs ---
        country = request.form["country"]
        region = request.form["region"]
        date_str = request.form["date"]
        virus_strain = request.form["virus_strain"]
        transmission = request.form["transmission_type"]
        exposure = request.form["exposure_source"]
        gender = request.form["gender"]
        patient_age = float(request.form["patient_age"])
        recovery_days = float(request.form["recovery_days"])
        quarantine_days = float(request.form["quarantine_days"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        rodent_index = float(request.form["rodent_presence_index"])
        population_density = float(request.form["population_density"])
        air_quality = float(request.form["air_quality_index"])

        # Symptoms (checkboxes)
        selected_symptoms = request.form.getlist("symptoms")

        # --- Parse date ---
        date = pd.to_datetime(date_str)
        year = date.year
        month = date.month
        week = int(date.isocalendar().week)
        day_of_week = date.dayofweek

        # --- Encode categoricals ---
        country_code = country_encoder.transform([country])[0]
        region_code = region_encoder.transform([region])[0]
        strain_code = strain_encoder.transform([virus_strain])[0]
        transmission_code = transmission_encoder.transform([transmission])[0]
        exposure_code = exposure_encoder.transform([exposure])[0]
        gender_code = gender_encoder.transform([gender])[0]

        # --- Build symptom indicators ---
        symptom_values = {}
        for symptom in KNOWN_SYMPTOMS:
            col_name = f"symptom_{symptom.lower().replace(' ', '_')}"
            symptom_values[col_name] = 1 if symptom in selected_symptoms else 0

        symptom_count = sum(symptom_values.values())

        # Hospitalization and fatality flags (unknown at prediction time, use 0)
        hospitalization_flag = 0
        fatality_flag = 0

        # --- Build feature dict in exact training order ---
        feature_dict = {
            "country_code": country_code,
            "region_code": region_code,
            "strain_code": strain_code,
            "transmission_code": transmission_code,
            "exposure_code": exposure_code,
            "gender_code": gender_code,
            "year": year,
            "month": month,
            "week": week,
            "day_of_week": day_of_week,
            "patient_age": patient_age,
            "recovery_days": recovery_days,
            "quarantine_days": quarantine_days,
            "symptom_count": symptom_count,
            "temperature_celsius": temperature,
            "humidity_percent": humidity,
            "rodent_presence_index": rodent_index,
            "population_density": population_density,
            "air_quality_index": air_quality,
            "hospitalization_flag": hospitalization_flag,
            "fatality_flag": fatality_flag,
        }
        # Add symptom columns
        feature_dict.update(symptom_values)

        # Build DataFrame in exact feature order
        X_input = pd.DataFrame([feature_dict])[feature_cols]

        # Impute (should be no-ops if all values provided)
        X_input = pd.DataFrame(
            imputer.transform(X_input), columns=feature_cols
        )

        # Scale numeric features
        X_input[num_features] = scaler.transform(X_input[num_features])

        # --- Predict ---
        prob = model.predict_proba(X_input.values)[0, 1]
        risk_level = "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low"

        result = {
            "probability": round(prob * 100, 1),
            "risk_level": risk_level,
            "country": country,
            "region": region,
            "date": date_str,
            "virus_strain": virus_strain,
            "symptoms": ", ".join(selected_symptoms) if selected_symptoms else "None",
        }
        return render_template("result.html", result=result)

    except ValueError as e:
        error_msg = str(e)
        # Handle unseen labels gracefully
        if "unseen labels" in error_msg or "not been fitted" in error_msg:
            error_msg = f"Unknown value entered: {error_msg}. Please select from the dropdown options."
        return render_template(
            "index.html",
            error=error_msg,
            countries=sorted(country_encoder.classes_.tolist()),
            regions=sorted(region_encoder.classes_.tolist()),
            strains=sorted(strain_encoder.classes_.tolist()),
            transmissions=sorted(transmission_encoder.classes_.tolist()),
            exposures=sorted(exposure_encoder.classes_.tolist()),
            genders=sorted(gender_encoder.classes_.tolist()),
            symptoms=KNOWN_SYMPTOMS,
        )
    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}",
            countries=sorted(country_encoder.classes_.tolist()),
            regions=sorted(region_encoder.classes_.tolist()),
            strains=sorted(strain_encoder.classes_.tolist()),
            transmissions=sorted(transmission_encoder.classes_.tolist()),
            exposures=sorted(exposure_encoder.classes_.tolist()),
            genders=sorted(gender_encoder.classes_.tolist()),
            symptoms=KNOWN_SYMPTOMS,
        )


if __name__ == "__main__":
    app.run(debug=True, port=5050)