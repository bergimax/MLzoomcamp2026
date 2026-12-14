import requests

# Cambia questo URL con quello del tuo deploy cloud quando sarà online
URL = "http://127.0.0.1:5000/predict"

casi_test = [
    (
        "Macchina normale (atteso: OK)",
        {
            "Type": "M",
            "Air temperature": 298.5,
            "Process temperature": 308.8,
            "Rotational speed": 1550,
            "Torque": 38.0,
            "Tool wear": 45
        }
    ),
    (
        "Sovraccarico / usura alta (atteso: GUASTO)",
        {
            "Type": "L",
            "Air temperature": 300.5,
            "Process temperature": 309.2,
            "Rotational speed": 1320,
            "Torque": 65.5,
            "Tool wear": 215
        }
    )
]

for descrizione, payload in casi_test:
    print(f"\n--- {descrizione} ---")
    response = requests.post(URL, json=payload, timeout=10)
    print("Status code:", response.status_code)
    print("Risposta:", response.json())