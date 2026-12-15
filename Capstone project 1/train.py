import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from xgboost import XGBClassifier


def load_data(csv_path="data/ai4i2020.csv"):
    if os.path.exists(csv_path):
        print(f"Caricamento dataset locale da {csv_path}...")
        df = pd.read_csv(csv_path)
    else:
        print("CSV locale non trovato. Scaricamento da UCI Repository...")
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=601)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"Dataset salvato in {csv_path}")
    return df


def prepare_features(df):
    df = df.copy()
    # Uniforma nomi colonne rimuovendo unità tra parentesi es. [K], [Nm]
    df.columns = df.columns.str.replace(r"\s*\[.*?\]", "", regex=True)

    # Rimozione ID e colonne di data leakage
    drop_cols = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Feature engineering fisico
    df["Temp_diff"] = df["Process temperature"] - df["Air temperature"]
    df["Power"] = df["Torque"] * (df["Rotational speed"] * 2 * np.pi / 60)
    df["Overstrain"] = df["Tool wear"] * df["Torque"]

    # Codifica ordinale della qualità prodotto
    df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})

    X = df.drop(columns=["Machine failure"])
    y = df["Machine failure"]
    return X, y


def main():
    df = load_data()
    X, y = prepare_features(df)

    # Split stratificato: test 20%, poi validation 20% del restante (~64/16/20)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("Avvio GridSearchCV per XGBoost...")
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 6],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0]
    }

    grid = GridSearchCV(
        estimator=XGBClassifier(
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=42
        ),
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print("Migliori parametri:", grid.best_params_)

    # Ottimizzazione soglia per massimizzare F1-score sul VALIDATION set
    val_probs = best_model.predict_proba(X_val)[:, 1]
    soglie = np.arange(0.10, 0.95, 0.05)
    best_soglia = round(float(max(
        soglie,
        key=lambda s: f1_score(y_val, (val_probs >= s).astype(int), zero_division=0)
    )), 2)

    # Valutazione finale sul TEST set con la soglia scelta sul validation
    probs = best_model.predict_proba(X_test)[:, 1]

    preds = (probs >= best_soglia).astype(int)
    print(f"\n--- Metriche Test Set (Soglia: {best_soglia:.2f}) ---")
    print(f"Precision: {precision_score(y_test, preds, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, preds, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, preds, zero_division=0):.4f}")
    print(f"PR-AUC:    {average_precision_score(y_test, probs):.4f}")

    # Salvataggio pacchetto completo
    pacchetto = {
        "nome": "XGBoost (Tuned)",
        "modello": best_model,
        "soglia": best_soglia,
        "scaler": None,
        "feature_names": list(X_train.columns)
    }

    output_file = "best_model_ai4i.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(pacchetto, f)
    print(f"\nModello salvato con successo in '{output_file}'")


if __name__ == "__main__":
    main()