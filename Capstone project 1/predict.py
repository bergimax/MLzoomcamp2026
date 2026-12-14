import pickle
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

# Carica il modello UNA sola volta all'avvio (ottimizzato per cold start serverless)
with open("best_model_ai4i.pkl", "rb") as f:
    saved = pickle.load(f)

MODEL = saved["modello"]
SCALER = saved["scaler"]
SOGLIA = saved["soglia"]
FEATURE_NAMES = saved["feature_names"]
TYPE_MAP = {"L": 0, "M": 1, "H": 2}


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "modello": saved["nome"],
        "soglia": SOGLIA
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"errore": "Invia un JSON valido nel body della richiesta"}), 400

    try:
        # 1. Estrai i 6 sensori grezzi dal JSON
        tipo = TYPE_MAP[str(data["Type"]).upper()]
        air_temp = float(data["Air temperature"])
        proc_temp = float(data["Process temperature"])
        rpm = float(data["Rotational speed"])
        torque = float(data["Torque"])
        tool_wear = float(data["Tool wear"])

        # 2. Ricrea le feature fisiche esattamente come nel training
        features_dict = {
            "Type": tipo,
            "Air temperature": air_temp,
            "Process temperature": proc_temp,
            "Rotational speed": rpm,
            "Torque": torque,
            "Tool wear": tool_wear,
            "Temp_diff": proc_temp - air_temp,
            "Power": torque * (rpm * 2 * np.pi / 60),
            "Overstrain": tool_wear * torque
        }

        # 3. Ordina le colonne esattamente come le aspetta il modello
        X = np.array([[features_dict[col] for col in FEATURE_NAMES]])

        if SCALER is not None:
            X = SCALER.transform(X)

        # 4. Predizione
        prob = float(MODEL.predict_proba(X)[0, 1])
        pred = int(prob >= SOGLIA)

        return jsonify({
            "predizione": pred,
            "stato": "GUASTO" if pred == 1 else "OK",
            "probabilita_guasto": round(prob, 4),
            "soglia_usata": SOGLIA
        })

    except KeyError as e:
        return jsonify({"errore": f"Campo mancante o non valido: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"errore": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)