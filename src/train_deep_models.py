import pandas as pd
import numpy as np
import os
import tensorflow as tf
import joblib
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, LSTM, Input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from data_loader_cicids import load_and_process_cicids2017

# Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(current_dir, "..", "data")
MODEL_DIR = os.path.join(current_dir, "..", "models_deep")

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

def build_dnn(input_shape, num_classes):
    model = Sequential([
        Dense(128, activation='relu', input_shape=input_shape),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_cnn1d(input_shape, num_classes):
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_lstm(input_shape, num_classes):
    model = Sequential([
        LSTM(64, input_shape=input_shape),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_autoencoder(input_dim):
    # Encoder
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(32, activation='relu')(input_layer)
    encoded = Dense(16, activation='relu')(encoded)
    
    # Decoder
    decoded = Dense(32, activation='relu')(encoded)
    decoded = Dense(input_dim, activation='sigmoid')(decoded) # Sigmoid if data is 0-1 scaled
    
    autoencoder = Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder

def train_and_evaluate():
    print("Loading Data...")
    df = load_and_process_cicids2017(DATA_DIR)
    
    if df is None:
        print("Failed to load data.")
        return

    # Preprocessing
    X = df.drop('Label', axis=1)
    y = df['Label']
    
    # Encode Labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    num_classes = len(le.classes_)
    print(f"Classes: {le.classes_}")
    
    # Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
    
    # Reshape for CNN and LSTM (samples, time_steps, features)
    # Here we treat features as time steps for simplicity in 1D analysis
    X_train_reshaped = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test_reshaped = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    results = {}
    
    # --- 1. DNN (Dense Neural Network) ---
    print("\n--- Training DNN ---")
    dnn = build_dnn((X_train.shape[1],), num_classes)
    dnn.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    loss, acc = dnn.evaluate(X_test, y_test, verbose=0)
    results['DNN'] = acc
    print(f"DNN Accuracy: {acc:.4f}")
    
    # Save DNN Model and Scaler
    print("Saving DNN model and artifacts...")
    dnn.save(os.path.join(MODEL_DIR, "dnn_model.keras"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder_deep.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "feature_names_deep.pkl"))
    print("DNN model saved.")
    
    # --- 2. CNN-1D ---
    print("\n--- Training CNN-1D ---")
    cnn = build_cnn1d((X_train.shape[1], 1), num_classes)
    cnn.fit(X_train_reshaped, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    loss, acc = cnn.evaluate(X_test_reshaped, y_test, verbose=0)
    results['CNN-1D'] = acc
    print(f"CNN-1D Accuracy: {acc:.4f}")
    
    print("Saving CNN model...")
    cnn.save(os.path.join(MODEL_DIR, "cnn_model.keras"))

    # --- 3. LSTM ---
    print("\n--- Training LSTM ---")
    # LSTM can be slow, so we might use fewer epochs or a subset if dataset is huge
    lstm = build_lstm((X_train.shape[1], 1), num_classes)
    lstm.fit(X_train_reshaped, y_train, epochs=3, batch_size=64, validation_split=0.1, verbose=1)
    loss, acc = lstm.evaluate(X_test_reshaped, y_test, verbose=0)
    results['LSTM'] = acc
    print(f"LSTM Accuracy: {acc:.4f}")

    print("Saving LSTM model...")
    lstm.save(os.path.join(MODEL_DIR, "lstm_model.keras"))

    # --- 4. Autoencoder (Anomaly Detection Approach) ---
    print("\n--- Training Autoencoder (Unsupervised) ---")
    # Train only on BENIGN data (Normal)
    # We need to find the index for BENIGN
    try:
        benign_idx = le.transform(['BENIGN'])[0]
        X_train_normal = X_train[y_train == benign_idx]
        X_test_normal = X_test[y_test == benign_idx]
        X_test_anomaly = X_test[y_test != benign_idx]
        
        # Autoencoder needs 0-1 scaling usually for sigmoid, but we used StandardScaler. 
        # Let's re-scale for AE or use linear activation. We'll stick to StandardScaler + Linear/Relu or just use MSE loss.
        # Ideally MinMax is better for AE reconstruction with Sigmoid.
        
        ae = build_autoencoder(X_train.shape[1])
        ae.fit(X_train_normal, X_train_normal, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
        
        print("Saving Autoencoder model...")
        ae.save(os.path.join(MODEL_DIR, "autoencoder_model.keras"))
        
        # Evaluate using Reconstruction Error
        # Predict on test set
        reconstructions = ae.predict(X_test)
        mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)
        
        # Determine threshold (e.g., 95th percentile of normal validation data)
        # For simplicity, let's just check separation
        
        # This is a binary classification task (Normal vs Attack)
        # We need to map y_test to binary
        y_test_binary = (y_test != benign_idx).astype(int) # 1 for Attack, 0 for Normal
        
        # Simple thresholding for accuracy calculation
        threshold = np.percentile(mse[y_test == benign_idx], 95)
        y_pred_ae = (mse > threshold).astype(int)
        
        acc_ae = accuracy_score(y_test_binary, y_pred_ae)
        results['Autoencoder (Binary)'] = acc_ae
        print(f"Autoencoder Binary Accuracy (Normal vs Attack): {acc_ae:.4f}")
        
    except Exception as e:
        print(f"Skipping Autoencoder evaluation: {e}")

    print("\n--- Final Comparison Results ---")
    for name, acc in results.items():
        print(f"{name}: {acc:.4f}")

if __name__ == "__main__":
    train_and_evaluate()