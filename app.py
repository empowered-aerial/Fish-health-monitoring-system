from flask import Flask, jsonify, send_file
from flask_cors import CORS
import serial
import serial.tools.list_ports
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
import threading
from datetime import datetime
import os

warnings.filterwarnings("ignore", message="X does not have valid feature names")

app = Flask(__name__)
CORS(app)

# Global variables
latest_data = []
max_rows = 100  # Keep last 100 readings

# ML Model Setup
print("🔍 Loading dataset and training model...")
df = pd.read_csv("pond_iot_with_salinity_DO_modified (1).csv")

expected_cols = ["water_temp", "water_ph", "tds", "salinity", "dissolved_oxygen", "fhi_interpretation"]
missing = [c for c in expected_cols if c not in df.columns]
if missing:
    raise Exception(f"Missing columns in dataset: {missing}")

X = df[["water_temp", "water_ph", "tds", "salinity", "dissolved_oxygen"]]
y = df["fhi_interpretation"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("✅ Model training complete!")
print(f"📊 Model accuracy: {model.score(X_test, y_test)*100:.2f}%\n")

def detect_esp32_port():
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if "USB" in port.description or "UART" in port.description or "ESP32" in port.description:
            return port.device
    return None

def suggest_species(temp, salinity, do):
    species = []
    if 12 <= temp <= 18 and salinity < 1 and do > 6:
        species.append("Rainbow Trout")
    if 18 <= temp <= 24 and salinity < 1 and do > 5:
        species.append("Mahseer")
    if 25 <= temp <= 32 and salinity < 1 and do > 5:
        species.extend(["Rohu", "Catla"])
    if 22 <= temp <= 32 and salinity <= 5 and do > 4:
        species.append("Tilapia")
    if 26 <= temp <= 33 and salinity < 1 and do > 3:
        species.append("Pangasius")
    if 25 <= temp <= 30 and 10 <= salinity <= 35 and do > 4:
        species.append("Milkfish")
    if 26 <= temp <= 32 and 0 <= salinity <= 35 and do > 4:
        species.append("Seabass")
    if 25 <= temp <= 30 and 30 <= salinity <= 35 and do > 5:
        species.append("Cobia")
    return species if species else ["No ideal species"]

def read_sensor_data():
    global latest_data
    
    port_name = detect_esp32_port()
    if port_name is None:
        print("❌ No ESP32 found. Check your USB connection!")
        return
    
    print(f"🔌 ESP32 detected on {port_name}")
    ser = serial.Serial(port_name, 115200, timeout=2)
    time.sleep(2)
    ser.reset_input_buffer()
    print("✅ Connected to ESP32 successfully!\n")
    
    while True:
        if ser.in_waiting > 0:
            try:
                line = ser.readline().decode('utf-8').strip()
                if not line or "temp" in line.lower() or "ph" in line.lower():
                    continue
                
                data = line.split(',')
                if len(data) != 5:
                    continue
                
                temp = float(data[0])
                ph = float(data[1])
                tds = float(data[2])
                salinity = float(data[3])
                dissolved_oxygen = float(data[4])
                
                sample = [[temp, ph, tds, salinity, dissolved_oxygen]]
                sample_scaled = scaler.transform(sample)
                prediction = model.predict(sample_scaled)
                category = label_encoder.inverse_transform(prediction)[0]
                
                species_list = suggest_species(temp, salinity, dissolved_oxygen)
                species_text = ", ".join(species_list)
                
                reading = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "temp": round(temp, 2),
                    "ph": round(ph, 2),
                    "tds": round(tds, 1),
                    "salinity": round(salinity, 4),
                    "do": round(dissolved_oxygen, 2),
                    "health": category,
                    "species": species_text
                }
                
                latest_data.insert(0, reading)
                if len(latest_data) > max_rows:
                    latest_data.pop()
                
                print(f"✓ Reading: {temp:.2f}°C | pH {ph:.2f} | {category}")
                
            except Exception as e:
                print(f"⚠ Error: {e}")
                continue

# Start sensor reading in background thread
sensor_thread = threading.Thread(target=read_sensor_data, daemon=True)
sensor_thread.start()

@app.route('/')
def index():
    # Serve index.html from the same directory as app.py
    return send_file('index.html')

@app.route('/api/data')
def get_data():
    return jsonify(latest_data)

if __name__ == '__main__':
    print("\n🌐 Server starting...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("🛑 Press CTRL+C to stop\n")
    app.run(debug=True, host='0.0.0.0', port=5000)