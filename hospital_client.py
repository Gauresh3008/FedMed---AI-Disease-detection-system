import numpy as np
import tensorflow as tf
from tensorflow import keras
import requests
import json
import base64
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

print("--- Initializing Research-Grade Hospital Node ---")

# ==========================================
# 1. Load & Preprocess REAL Clinical Data
# ==========================================
print("1. Loading real Wisconsin Breast Cancer dataset...")
data = load_breast_cancer()
X = data.data   
y = data.target # 0 = Malignant (Cancer), 1 = Benign (Healthy)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 2. Define the Deep Learning Architecture
# ==========================================
print("2. Building the Deep Learning model...")
model = keras.Sequential([
    keras.layers.Dense(32, activation='relu', input_shape=(30,)),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ==========================================
# 3. The Federated Learning Loop
# ==========================================
import sys
HOSPITAL_ID = sys.argv[1] if len(sys.argv) > 1 else "Hospital_A"
print(f"Assigning Node ID: {HOSPITAL_ID}")
SECRET_KEY = b'MySuperSecretKey' 
url = "http://localhost:3001/api/submit-weights"
NUM_FEDERATED_ROUNDS = 5 

for round_num in range(1, NUM_FEDERATED_ROUNDS + 1):
    print(f"\n========================================")
    print(f"   STARTING FEDERATED ROUND {round_num}/{NUM_FEDERATED_ROUNDS}")
    print(f"========================================")
    
    model.fit(X_train_scaled, y_train, epochs=5, verbose=1)
    
    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"🎯 TRUE VALIDATION ACCURACY: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    
    local_weights = model.get_weights()
    serializable_weights = [layer.tolist() for layer in local_weights]
    
    json_data = json.dumps(serializable_weights)
    cipher = AES.new(SECRET_KEY, AES.MODE_CBC)
    ct_bytes = cipher.encrypt(pad(json_data.encode('utf-8'), AES.block_size))
    
    payload = {
        "hospital_id": HOSPITAL_ID,
        "iv": base64.b64encode(cipher.iv).decode('utf-8'),
        "ciphertext": base64.b64encode(ct_bytes).decode('utf-8')
    }
    
    print("-> Transmitting to Aggregator. Waiting for peers...")
    try:
        response = requests.post(url, json=payload)
        server_data = response.json()
        
        if 'global_weights' in server_data:
            print(f"📥 Received Global Model for Round {round_num}!")
            new_global_weights = [np.array(layer) for layer in server_data['global_weights']]
            model.set_weights(new_global_weights)
            print("✅ Brain updated with collective knowledge!")
            
            # --- THE NEW EVALUATION BLOCK ---
            if round_num == NUM_FEDERATED_ROUNDS:
                print("\n========================================")
                print("   FINAL MEDICAL EVALUATION METRICS")
                print("========================================")
                
                # Generate predictions
                y_pred_probs = model.predict(X_test_scaled, verbose=0)
                y_pred = (y_pred_probs > 0.5).astype(int)
                
                # Calculate metrics specifically for the Malignant class (0)
                cm = confusion_matrix(y_test, y_pred)
                precision = precision_score(y_test, y_pred, pos_label=0)
                recall = recall_score(y_test, y_pred, pos_label=0)
                f1 = f1_score(y_test, y_pred, pos_label=0)
                
                print("\n🔬 CONFUSION MATRIX:")
                print(f"True Malignant Detected:  {cm[0][0]}")
                print(f"False Benign (MISSED!):   {cm[0][1]}  <-- Keep this as close to 0 as possible!")
                print(f"False Malignant (Scare):  {cm[1][0]}")
                print(f"True Benign Detected:     {cm[1][1]}")
                
                print(f"\n📈 PRECISION: {precision:.4f} (When it says Cancer, it is right {precision * 100:.1f}% of the time)")
                print(f"🚨 RECALL:    {recall:.4f} (It successfully found {recall * 100:.1f}% of all actual Cancers)")
                print(f"⚖️ F1-SCORE:  {f1:.4f}")
            # --------------------------------
            
    except Exception as e:
        print("❌ Connection failed.", e)
        break