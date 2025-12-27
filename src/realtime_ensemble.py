import os
import time
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from collections import defaultdict
import glob

# Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(current_dir, "..", "models_deep")
DATA_DIR = os.path.join(current_dir, "..", "data")

class EnsembleDetector:
    def __init__(self):
        print("Loading Ensemble Models...")
        try:
            # Load Base Models
            self.dnn = tf.keras.models.load_model(os.path.join(MODEL_DIR, "dnn_model.keras"))
            self.cnn = tf.keras.models.load_model(os.path.join(MODEL_DIR, "cnn_model.keras"))
            self.lstm = tf.keras.models.load_model(os.path.join(MODEL_DIR, "lstm_model.keras"))
            self.ae = tf.keras.models.load_model(os.path.join(MODEL_DIR, "autoencoder_model.keras"))
            
            # Load Meta Learner and Artifacts
            self.meta_model = joblib.load(os.path.join(MODEL_DIR, "ensemble_meta_model.pkl"))
            self.scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
            self.label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder_deep.pkl"))
            self.feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names_deep.pkl"))
            
            print("All Ensemble models loaded successfully.")
        except Exception as e:
            print(f"Error loading models: {e}")
            exit(1)
            
    def preprocess(self, df):
        # Ensure columns match
        # (Simplified for simulation: we assume df is already close to correct format)
        # In real usage, we'd need the full feature extraction pipeline here.
        
        # Align columns
        df = df.reindex(columns=self.feature_names, fill_value=0)
        
        # Scale
        X = self.scaler.transform(df)
        return X

    def predict(self, X):
        # 1. DNN Prediction
        pred_dnn = self.dnn.predict(X, verbose=0)
        
        # 2. Reshape for CNN/LSTM
        X_reshaped = X.reshape((X.shape[0], X.shape[1], 1))
        
        # 3. CNN Prediction
        pred_cnn = self.cnn.predict(X_reshaped, verbose=0)
        
        # 4. LSTM Prediction
        pred_lstm = self.lstm.predict(X_reshaped, verbose=0)
        
        # 5. Autoencoder Prediction (MSE)
        reconstructions = self.ae.predict(X, verbose=0)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1).reshape(-1, 1)
        
        # 6. Stack Features
        meta_features = np.hstack([pred_dnn, pred_cnn, pred_lstm, mse])
        
        # 7. Meta-Learner Prediction
        final_pred_idx = self.meta_model.predict(meta_features)
        final_pred_label = self.label_encoder.inverse_transform(final_pred_idx)
        
        return final_pred_label

    def simulate_from_csv(self, num_samples=10):
        """
        Simulates traffic by reading from a CSV file and running ensemble predictions.
        """
        # Find a CSV file
        csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
        if not csv_files:
            print("[SIMULATION ERROR] No CSV files found in data directory.")
            return

        # Pick one with attacks preferably
        csv_path = csv_files[0]
        for f in csv_files:
            if "DDos" in f or "PortScan" in f:
                csv_path = f
                break
        
        print(f"\n[SIMULATION] Loading data from {os.path.basename(csv_path)}...")
        
        # Load a chunk
        df = pd.read_csv(csv_path, nrows=1000)
        
        # Clean column names
        df.columns = df.columns.str.strip()
        
        # Separate Label
        if 'Label' in df.columns:
            labels = df['Label']
            # Don't drop yet, we need it for filtering
        else:
            labels = None
            
        # Select random samples (Try to get a mix if possible)
        if labels is not None:
            attack_indices = df[df['Label'] != 'BENIGN'].index
            benign_indices = df[df['Label'] == 'BENIGN'].index
            
            samples_to_take = []
            if len(attack_indices) > 0:
                samples_to_take.extend(np.random.choice(attack_indices, min(len(attack_indices), num_samples // 2), replace=False))
            
            remaining = num_samples - len(samples_to_take)
            if len(benign_indices) > 0:
                samples_to_take.extend(np.random.choice(benign_indices, min(len(benign_indices), remaining), replace=False))
                
            indices = np.array(samples_to_take)
            np.random.shuffle(indices)
        else:
            indices = np.random.choice(df.index, num_samples, replace=False)
            
        samples = df.loc[indices]
        
        # Now drop label from samples if present
        if 'Label' in samples.columns:
            samples = samples.drop(columns=['Label'])
            
        true_labels = labels.loc[indices] if labels is not None else ["Unknown"] * len(indices)
        
        print(f"Processing {num_samples} samples with Ensemble Model...")
        
        X = self.preprocess(samples)
        predictions = self.predict(X)
        
        print("\n--- Ensemble Prediction Results ---")
        print(f"{'True Label':<25} | {'Ensemble Prediction':<25} | {'Status'}")
        print("-" * 65)
        
        for true_lbl, pred_lbl in zip(true_labels, predictions):
            status = "CORRECT" if true_lbl == pred_lbl else "MISMATCH"
            # Highlight attacks
            if pred_lbl != "BENIGN":
                pred_lbl = f"*** {pred_lbl} ***"
            
            print(f"{str(true_lbl):<25} | {str(pred_lbl):<25} | {status}")

if __name__ == "__main__":
    detector = EnsembleDetector()
    detector.simulate_from_csv(num_samples=10)
