#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)
from xgboost import XGBClassifier

# Impostazioni grafiche pulite
sns.set_theme(style="whitegrid", palette="muted")


dataset = fetch_ucirepo(id=601)
df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)

# Uniforma i nomi delle colonne (rimuove eventuali unità tra parentesi es. "[K]", "[Nm]")
df.columns = df.columns.str.replace(r"\s*\[.*?\]", "", regex=True)

numeric_sensors = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

# 1. PULIZIA NOMI COLONNE E RIMOZIONE DATA LEAKAGE

# Rimuove eventuali unità di misura tra parentesi quadre
df.columns = df.columns.str.replace(r"\s*\[.*?\]", "", regex=True)

# Colonne da scartare: ID univoci e i 5 codici di guasto
colonne_da_rimuovere = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
df_clean = df.drop(columns=[c for c in colonne_da_rimuovere if c in df.columns]).copy()

# 2. FEATURE ENGINEERING
# Differenza di temperatura: indica problemi di dissipazione del calore
df_clean["Temp_diff"] = df_clean["Process temperature"] - df_clean["Air temperature"]

# Potenza meccanica approssimativa: Torque * velocità angolare
df_clean["Power"] = df_clean["Torque"] * (df_clean["Rotational speed"] * 2 * np.pi / 60)

# Sforzo cumulato: usura utensile moltiplicata per la coppia
df_clean["Overstrain"] = df_clean["Tool wear"] * df_clean["Torque"]

# 3. CODIFICA DELLA VARIABILE CATEGORICA 'Type'
df_clean["Type"] = df_clean["Type"].map({"L": 0, "M": 1, "H": 2})

# 4. SEPARAZIONE FEATURE E TARGET
X = df_clean.drop(columns=["Machine failure"])
y = df_clean["Machine failure"]

# Test set (20%) tenuto da parte per la valutazione finale
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Validation set (20% del restante) usato per scegliere la soglia di decisione
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.2,
    stratify=y_train_full,
    random_state=42
)

# 6. STANDARDIZZAZIONE

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Riproducibilità
np.random.seed(42)
torch.manual_seed(42)

# Calcolo del peso per la classe minoritaria 
pos_weight_val = (y_train == 0).sum() / (y_train == 1).sum()

# Funzione di valutazione comune
risultati = []

def valuta_modello(nome, y_true, y_prob, soglia=0.5):
    y_pred = (y_prob >= soglia).astype(int)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, y_prob)

    risultati.append({
        "Modello": nome,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-score": round(f1, 4),
        "PR-AUC": round(pr_auc, 4)
    })
    print(f"\n--- {nome} ---")
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Reale: OK (0)", "Reale: Guasto (1)"],
        columns=["Predetto: OK (0)", "Predetto: Guasto (1)"]
    )
    print(cm_df)

# Soglie da testare: 0.10, 0.15, 0.20, ..., 0.90
soglie = np.arange(0.10, 0.95, 0.05)

# ## LOGISTIC REGRESSION
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)

lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
valuta_modello("Logistic Regression", y_test, lr_probs)

# ## XGBOOST

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=pos_weight_val,
    eval_metric="aucpr",
    random_state=42
)
xgb.fit(X_train, y_train)

xgb_probs = xgb.predict_proba(X_test)[:, 1]
valuta_modello("XGBoost", y_test, xgb_probs)

# ## DEEP LEARNING: MLP IN PYTORCH
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Conversione in tensori PyTorch
X_tr_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_tr_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
X_te_t = torch.tensor(X_test_scaled, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)

class PredictiveMaintenanceMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)  # Output logit (senza Sigmoid, gestita dalla loss)
        )

    def forward(self, x):
        return self.net(x)

model = PredictiveMaintenanceMLP(input_dim=X_train_scaled.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Loop di addestramento
epochs = 40
model.train()
for epoch in range(epochs):
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

# Probabilità su validation (per la soglia) e test (per la valutazione)
model.eval()
with torch.no_grad():
    mlp_val_probs = torch.sigmoid(model(X_val_t.to(device))).cpu().numpy().flatten()
    mlp_probs = torch.sigmoid(model(X_te_t.to(device))).cpu().numpy().flatten()

valuta_modello("PyTorch MLP", y_test, mlp_probs)

## Modifiche delle soglie
# (nome, probabilità su validation, probabilità su test)
modelli_probs = [
    ("Logistic Regression", lr.predict_proba(X_val_scaled)[:, 1], lr_probs),
    ("XGBoost", xgb.predict_proba(X_val)[:, 1], xgb_probs),
    ("MLP", mlp_val_probs, mlp_probs)
]

# Soglia scelta sul VALIDATION, metriche calcolate sul TEST
for nome, val_probs, probs in modelli_probs:
    best_soglia = max(
        soglie,
        key=lambda s: f1_score(y_val, (val_probs >= s).astype(int), zero_division=0)
    )
    valuta_modello(nome, y_test, probs, soglia=best_soglia)

# ## Tabella riassuntiva

df_risultati = pd.DataFrame(risultati).sort_values(by="F1-score", ascending=False)
print("\n=========== CONFRONTO FINALE (SOGLIA OTTIMIZZATA) ===========")
print(df_risultati.to_string(index=False))