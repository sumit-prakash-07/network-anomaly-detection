import pandas as pd
import numpy as np
import os
import tensorflow as tf
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from data_loader_cicids import load_and_process_cicids2017

# Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(current_dir, "..", "data")
MODEL_DIR = os.path.join(current_dir, "..", "models_deep")

def train_ensemble():
    print("--- Loading Data for Ensemble Training ---")
    df = load_and_process_cicids2017(DATA_DIR)
    
    if df is None:
        print("Failed to load data.")
        return

    # Preprocessing (Must match original training exactly)
    X = df.drop('Label', axis=1)
    y = df['Label']
    
    # Encode Labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"Classes: {le.classes_}")
    
    # Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split Data (We need a hold-out set for the ensemble meta-learner)
    # Ideally: Train (Base Models) | Validation (Ensemble) | Test (Final Eval)
    # Since base models are already trained on X_train, we should use X_test to train the ensemble
    # to avoid overfitting (stacking on training data is bad).
    # However, for this demo, we'll split the data again to simulate a fresh validation set.
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
    
    # Reshape for CNN/LSTM
    X_test_reshaped = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    print("\n--- Loading Base Models ---")
    try:
        dnn_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "dnn_model.keras"))
        cnn_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "cnn_model.keras"))
        lstm_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "lstm_model.keras"))
        autoencoder_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "autoencoder_model.keras"))
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    print("\n--- Generating Predictions from Base Models ---")
    
    # 1. DNN Predictions (Probabilities)
    print("Getting DNN predictions...")
    dnn_probs = dnn_model.predict(X_test, verbose=0)
    
    # 2. CNN Predictions
    print("Getting CNN predictions...")
    cnn_probs = cnn_model.predict(X_test_reshaped, verbose=0)
    
    # 3. LSTM Predictions
    print("Getting LSTM predictions...")
    lstm_probs = lstm_model.predict(X_test_reshaped, verbose=0)
    
    # 4. Autoencoder Reconstruction Error (MSE)
    print("Getting Autoencoder errors...")
    reconstructions = autoencoder_model.predict(X_test, verbose=0)
    mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)
    mse = mse.reshape(-1, 1) # Reshape to column vector
    
    # --- STACKING ---
    # We combine the output probabilities of classifiers + the MSE of the autoencoder
    # This creates a new feature set for the Meta-Learner
    
    print("\n--- Creating Meta-Features ---")
    # Concatenate: [DNN_Probs (n_classes), CNN_Probs (n_classes), LSTM_Probs (n_classes), AE_MSE (1)]
    meta_features = np.hstack([dnn_probs, cnn_probs, lstm_probs, mse])
    
    print(f"Meta-Feature Shape: {meta_features.shape}")
    
    # Train Meta-Learner (Logistic Regression is common for stacking)
    print("\n--- Training Meta-Learner (Stacking) ---")
    # We split X_test further to train/test the meta learner
    X_meta_train, X_meta_test, y_meta_train, y_meta_test = train_test_split(meta_features, y_test, test_size=0.3, random_state=42)
    
    meta_model = LogisticRegression(max_iter=2000, multi_class='multinomial')
    meta_model.fit(X_meta_train, y_meta_train)
    
    # Evaluate
    y_meta_pred = meta_model.predict(X_meta_test)
    acc = accuracy_score(y_meta_test, y_meta_pred)
    
    print(f"\n>>> Ensemble Model Accuracy: {acc*100:.2f}%")
    
    # Handle missing classes in report safely
    unique_labels = sorted(list(set(y_meta_test) | set(y_meta_pred)))
    target_names = [le.classes_[i] for i in unique_labels]
    print(classification_report(y_meta_test, y_meta_pred, labels=unique_labels, target_names=target_names))
    
    # Save the Ensemble
    print("Saving Ensemble Artifacts...")
    joblib.dump(meta_model, os.path.join(MODEL_DIR, "ensemble_meta_model.pkl"))
    print("Saved 'ensemble_meta_model.pkl'")

if __name__ == "__main__":
    train_ensemble()
