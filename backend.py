# ----- backend.py -----
import threading
import time
import serial
import serial.tools.list_ports
import pandas as pd
from flask import Flask, jsonify, send_from_directory
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from flask_cors import CORS
import warnings

# ----- Flask App -----
app = Flask(__name__)
CORS(app)
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Shared list between Flask & Serial thread
data_records = []


# ----- Train ML Model -----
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
print(f"📊 Accuracy: {model.score(X_test, y_test)*100:.2f}%\n")


# ----- Detect ESP32 Port -----
def detect_esp32_port():
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if "USB" in port.description or "UART" in port.description or "ESP32" in port.description:
            return port.device
    return None


port_name = detect_esp32_port()
if port_name is None:
    raise Exception("❌ No ESP32 found. Check USB connection!")

print(f"🔌 ESP32 detected on {port_name}")

try:
    ser = serial.Serial(port_name, 115200, timeout=2)
    time.sleep(2)
    ser.reset_input_buffer()
except Exception as e:
    raise Exception(f"⚠ Could not open {port_name}: {e}")


# ----- Fish Species Suggestion -----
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


# ----- Background Thread -----
def read_serial_data():
    global data_records
    print("📡 Waiting for ESP32 sensor data...\n")

    while True:
        try:
            if ser.in_waiting > 0:
                line = ser.readline().decode(errors='ignore').strip()
                if not line:
                    continue

                parts = line.split(',')
                if len(parts) < 5:
                    print("⚠ Skipping malformed data:", line)
                    continue

                try:
                    # Example ESP32 output: 28.69,20.89,0,0.000,7.30
                    temp = float(parts[0])              # water temperature
                    _ = float(parts[1])                 # secondary sensor (ignored)
                    tds = float(parts[2])               # TDS
                    salinity = float(parts[3])          # salinity
                    ph = float(parts[4])                # pH
                    dissolved_oxygen = 6.5              # approximate or default
                except ValueError:
                    print("⚠ Value conversion failed for:", line)
                    continue

                # ML Prediction
                # ----- ML Prediction + Smart Override -----
                sample = [[temp, ph, tds, salinity, dissolved_oxygen]]
                sample_scaled = scaler.transform(sample)
                prediction = model.predict(sample_scaled)
                category = label_encoder.inverse_transform(prediction)[0]

                # ----- Override Rules (Expert-based Fine-tuning) -----
                if (25 <= temp <= 30 and 7.0 <= ph <= 7.5 and tds < 400 and salinity < 0.5 and dissolved_oxygen > 6):
                    category = "Excellent"
                elif (24 <= temp <= 32 and 6.5 <= ph <= 8.0 and tds < 600 and salinity < 1 and dissolved_oxygen > 5):
                    category = "Good"
                elif (20 <= temp <= 35 and 6.0 <= ph <= 8.5 and tds < 900 and salinity < 5 and dissolved_oxygen > 4):
                    category = "Moderate"
                else:
                    category = "Critical"

                # ----- Fish Suggestion -----
                species_list = suggest_species(temp, salinity, dissolved_oxygen)
                species_text = ", ".join(species_list)

                record = {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "temp": round(temp, 2),
                    "ph": round(ph, 2),
                    "tds": round(tds, 2),
                    "salinity": round(salinity, 3),
                    "do": dissolved_oxygen,
                    "health": category,
                    "species": species_text
                }

                data_records.insert(0, record)
                if len(data_records) > 100:
                    data_records = data_records[:100]

                print("✅ Data received:", record)

            else:
                # Avoid busy-loop CPU burn
                time.sleep(0.1)

        except Exception as e:
            print("⚠ Serial error:", e)
            time.sleep(1)
            continue


# ----- API Routes -----
@app.route("/api/data", methods=["GET"])
def get_data():
    # ✅ Always returns current shared list (live updates)
    return jsonify(data_records)


@app.route("/")
def serve_index():
    return send_from_directory(".", "index.html")


# ----- Start Serial Thread -----
thread = threading.Thread(target=read_serial_data, daemon=True)
thread.start()

# ----- Run Flask -----
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
