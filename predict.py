"""
Script Prediksi Nilai Pasar Pemain Sepak Bola (Versi Interaktif)
Project: Random Forest + Genetic Algorithm
"""

import joblib
import numpy as np
import pandas as pd
import os

# ==================================================
# Load Model
# ==================================================
MODEL_PATH = "models/rf_ga_best_model.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

# Urutan 16 fitur persis seperti X_train pada 2_pemodelan.ipynb
FEATURE_ORDER = [
    "Age", "Gls", "Ast", "xG", "xA", "SCA", "PrgP",
    "Pos_DF", "Pos_DF,FW", "Pos_DF,MF", "Pos_FW",
    "Pos_FW,DF", "Pos_FW,MF", "Pos_MF", "Pos_MF,DF", "Pos_MF,FW"
]


def get_float(prompt, default=0.0):
    while True:
        nilai = input(f"{prompt} (default={default}): ").strip()
        if nilai == "":
            return default
        try:
            return float(nilai)
        except ValueError:
            print("  → Masukkan angka yang valid!")


def predict_market_value(data: dict) -> float:
    df = pd.DataFrame([data], columns=FEATURE_ORDER)
    pred_log = model.predict(df)[0]
    return np.expm1(pred_log)


def main():
    print("\n" + "="*60)
    print("   PREDIKSI NILAI PASAR PEMAIN SEPAK BOLA")
    print("   Model: Random Forest + Genetic Algorithm")
    print("="*60)
    print("\nSilakan isi data pemain di bawah ini.")
    print("(Tekan Enter untuk memakai nilai default)\n")

    # --- Input Data ---
    age  = get_float("1. Usia pemain", 24)
    gls  = get_float("2. Jumlah Gol (Gls)", 0)
    ast  = get_float("3. Jumlah Assist (Ast)", 0)
    xg   = get_float("4. Expected Goals (xG)", 0)
    xa   = get_float("5. Expected Assists (xA)", 0)
    sca  = get_float("6. Shot-Creating Actions (SCA)", 0)
    prgp = get_float("7. Progressive Passes (PrgP)", 0)

    print("\n8. Pilih Posisi Pemain:")
    print("   1. Defender (DF)")
    print("   2. Midfielder (MF)")
    print("   3. Forward (FW)")
    print("   4. DF,MF / MF,DF")
    print("   5. FW,MF / MF,FW")
    print("   6. DF,FW / FW,DF")
    pos_choice = input("   Pilihan (1-6, default=2): ").strip() or "2"

    pos_map = {
        "1": "DF",
        "2": "MF",
        "3": "FW",
        "4": "DF,MF",
        "5": "FW,MF",
        "6": "DF,FW"
    }
    pos = pos_map.get(pos_choice, "MF")

    # --- One-hot Encoding Posisi (drop_first=False) ---
    pos_features = {
        "Pos_DF": 0, "Pos_DF,FW": 0, "Pos_DF,MF": 0,
        "Pos_FW": 0, "Pos_FW,DF": 0, "Pos_FW,MF": 0,
        "Pos_MF": 0, "Pos_MF,DF": 0, "Pos_MF,FW": 0
    }

    if pos == "DF":
        pos_features["Pos_DF"] = 1
    elif pos == "MF":
        pos_features["Pos_MF"] = 1
    elif pos == "FW":
        pos_features["Pos_FW"] = 1
    elif pos in ["DF,MF", "MF,DF"]:
        pos_features["Pos_DF,MF"] = 1
    elif pos in ["FW,MF", "MF,FW"]:
        pos_features["Pos_FW,MF"] = 1
    elif pos in ["DF,FW", "FW,DF"]:
        pos_features["Pos_DF,FW"] = 1

    input_data = {
        "Age": age,
        "Gls": gls,
        "Ast": ast,
        "xG": xg,
        "xA": xa,
        "SCA": sca,
        "PrgP": prgp,
        **pos_features
    }

    # --- Prediksi ---
    hasil = predict_market_value(input_data)

    # --- Tampilkan Hasil ---
    print("\n" + "="*60)
    print("           HASIL PREDIKSI NILAI PASAR")
    print("="*60)
    print(f" Usia pemain          : {age} tahun")
    print(f" Posisi               : {pos}")
    print(f" Gol / Assist         : {gls} / {ast}")
    print(f" xG / xA              : {xg} / {xa}")
    print(f" SCA                  : {sca}")
    print(f" Progressive Passes   : {prgp}")
    print("-"*60)
    print(f" ESTIMASI NILAI PASAR : € {hasil:,.0f}")
    print("="*60)

    print("\nCatatan:")
    print("- Model dilatih menggunakan data musim 2024/2025")
    print("- Fitur paling berpengaruh: Progressive Passes (PrgP), SCA, dan Usia")
    print("- Hasil merupakan estimasi berdasarkan statistik kinerja")
    print()


if __name__ == "__main__":
    main()