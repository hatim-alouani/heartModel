import tensorflow as tf
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

print("[+] Loading models...")
encoder = tf.keras.models.load_model("models/ecg_encoder.h5", compile=False)
rf_model = joblib.load("models/ecg_rf.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_sample(sample_csv):
    # Load data
    data = pd.read_csv(sample_csv, header=None).values

    # ✅ Drop the label column (last one)
    data = data[:, :-1]

    # Scale using saved scaler
    data_scaled = scaler.transform(data)

    # Extract features
    features = encoder.predict(data_scaled)

    # Predict using Random Forest
    preds = rf_model.predict(features)
    return preds

# Example: predict the test file
preds = predict_sample("data/mitbih_test.csv")
unique, counts = np.unique(preds, return_counts=True)
print("\n[✔] Predictions on test file:")
for label, count in zip(unique, counts):
    print(f"  Class {label}: {count} samples")

y_test = pd.read_csv("data/mitbih_test.csv", header=None).iloc[:, -1].values

print("\n[✔] Evaluation on test set:")
print(classification_report(y_test, preds))
print("Accuracy:", accuracy_score(y_test, preds))