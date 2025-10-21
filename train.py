import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import joblib
import os

# Check GPU
print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices('GPU'))

# -----------------------
# Load data
# -----------------------
def load_data():
    mitbih_train = pd.read_csv("data/mitbih_train.csv", header=None)
    mitbih_test = pd.read_csv("data/mitbih_test.csv", header=None)
    X_train = mitbih_train.iloc[:, :-1].values
    y_train = mitbih_train.iloc[:, -1].values.astype(int)
    X_test = mitbih_test.iloc[:, :-1].values
    y_test = mitbih_test.iloc[:, -1].values.astype(int)
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = load_data()

# Normalize input data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------
# Build Autoencoder
# -----------------------
def build_autoencoder(input_dim):
    inputs = Input(shape=(input_dim,))
    x = Dense(256, activation='relu', kernel_regularizer=l2(1e-4))(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    encoded = Dense(32, activation='relu', name='encoded')(x)

    # Decoder part
    x = Dense(128, activation='relu')(encoded)
    x = BatchNormalization()(x)
    decoded = Dense(input_dim, activation='linear')(x)

    autoencoder = Model(inputs, decoded)
    encoder = Model(inputs, encoded)
    return autoencoder, encoder

autoencoder, encoder = build_autoencoder(X_train.shape[1])

autoencoder.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1)

print("[+] Training autoencoder to learn ECG signal features...")
autoencoder.fit(
    X_train, X_train,
    validation_split=0.2,
    epochs=30,
    batch_size=128,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# -----------------------
# Extract learned features
# -----------------------
print("[+] Extracting features...")
X_train_encoded = encoder.predict(X_train)
X_test_encoded = encoder.predict(X_test)

# -----------------------
# Train Random Forest
# -----------------------
print("[+] Training Random Forest classifier...")
rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf.fit(X_train_encoded, y_train)

y_pred = rf.predict(X_test_encoded)

print("\n[✔] Model performance:")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# -----------------------
# Save models
# -----------------------
os.makedirs("models", exist_ok=True)
autoencoder.save("models/ecg_autoencoder.h5")
encoder.save("models/ecg_encoder.h5")
joblib.dump(rf, "models/ecg_rf.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\n[✔] Models saved in ./models/")
