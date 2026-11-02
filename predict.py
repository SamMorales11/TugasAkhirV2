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

FEATURE_ORDER = [
    "Age", "Gls", "Ast", "xG", "xA", "SCA", "PrgP",
    "Pos_DF,FW", "Pos_DF,MF", "Pos_FW", "Pos_FW,DF",
    "Pos_FW,MF", "Pos_MF", "Pos_MF,DF", "Pos_MF,FW",
    "Comp_eng Premier League", "Comp_es La Liga",
    "Comp_fr Ligue 1", "Comp_it Serie A"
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
    age = get_float("1. Usia pemain", 24)
    gls = get_float("2. Jumlah Gol (Gls)", 0)
    ast = get_float("3. Jumlah Assist (Ast)", 0)
    xg  = get_float("4. Expected Goals (xG)", 0)
    xa  = get_float("5. Expected Assists (xA)", 0)
    sca = get_float("6. Shot-Creating Actions (SCA)", 0)
    prgp = get_float("7. Progressive Passes (PrgP)", 0)

    print("\n8. Pilih Posisi Pemain:")
    print("   1. Defender (DF)")
    print("   2. Midfielder (MF)")
    print("   3. Forward (FW)")
    print("   4. DF,MF / MF,DF")
    print("   5. FW,MF / MF,FW")
    pos_choice = input("   Pilihan (1-5, default=2): ").strip() or "2"

    pos_map = {
        "1": "DF",
        "2": "MF",
        "3": "FW",
        "4": "DF,MF",
        "5": "FW,MF"
    }
    pos = pos_map.get(pos_choice, "MF")

    print("\n9. Pilih Liga:")
    print("   1. Premier League (Inggris)")
    print("   2. La Liga (Spanyol)")
    print("   3. Serie A (Italia)")
    print("   4. Bundesliga (Jerman)")
    print("   5. Ligue 1 (Prancis)")
    liga_choice = input("   Pilihan (1-5, default=1): ").strip() or "1"

    liga_map = {
        "1": "Premier League",
        "2": "La Liga",
        "3": "Serie A",
        "4": "Bundesliga",
        "5": "Ligue 1"
    }
    liga = liga_map.get(liga_choice, "Premier League")

    # --- One-hot Encoding Posisi ---
    pos_features = {
        "Pos_DF,FW": 0, "Pos_DF,MF": 0, "Pos_FW": 0, "Pos_FW,DF": 0,
        "Pos_FW,MF": 0, "Pos_MF": 0, "Pos_MF,DF": 0, "Pos_MF,FW": 0
    }

    if pos == "MF":
        pos_features["Pos_MF"] = 1
    elif pos == "FW":
        pos_features["Pos_FW"] = 1
    elif pos in ["DF,MF", "MF,DF"]:
        pos_features["Pos_DF,MF"] = 1
    elif pos in ["FW,MF", "MF,FW"]:
        pos_features["Pos_FW,MF"] = 1
    # DF murni → semua 0 (karena drop_first)

    # --- One-hot Encoding Liga ---
    # Catatan: Bundesliga adalah kategori baseline (semua 0)
    liga_features = {
        "Comp_eng Premier League": 0,
        "Comp_es La Liga": 0,
        "Comp_fr Ligue 1": 0,
        "Comp_it Serie A": 0
    }

    if liga == "Premier League":
        liga_features["Comp_eng Premier League"] = 1
    elif liga == "La Liga":
        liga_features["Comp_es La Liga"] = 1
    elif liga == "Ligue 1":
        liga_features["Comp_fr Ligue 1"] = 1
    elif liga == "Serie A":
        liga_features["Comp_it Serie A"] = 1
    # Bundesliga → semua tetap 0

    input_data = {
        "Age": age,
        "Gls": gls,
        "Ast": ast,
        "xG": xg,
        "xA": xa,
        "SCA": sca,
        "PrgP": prgp,
        **pos_features,
        **liga_features
    }

    # --- Prediksi ---
    hasil = predict_market_value(input_data)

    # --- Tampilkan Hasil ---
    print("\n" + "="*60)
    print("           HASIL PREDIKSI NILAI PASAR")
    print("="*60)
    print(f" Usia pemain          : {age} tahun")
    print(f" Posisi               : {pos}")
    print(f" Liga                 : {liga}")
    print(f" Gol / Assist         : {gls} / {ast}")
    print(f" xG / xA              : {xg} / {xa}")
    print(f" SCA                  : {sca}")
    print(f" Progressive Passes   : {prgp}")
    print("-"*60)
    print(f" ESTIMASI NILAI PASAR : € {hasil:,.0f}")
    print("="*60)

    print("\nCatatan:")
    print("- Model dilatih menggunakan data musim 2024/2025")
    print("- Fitur paling berpengaruh: Usia, SCA, dan Progressive Passes")
    print("- Hasil merupakan estimasi berdasarkan statistik kinerja")
    print()


if __name__ == "__main__":
    main()