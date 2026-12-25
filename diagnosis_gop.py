#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
diagnosis_gop.py
Membuktikan mengapa sebagian video manipulatif (Kelompok C) lolos dari Lapis 2 (GOP).

Hipotesis: I-frame yang dipaksa muncul tepat setelah titik potongan kadang jatuh pada
siklus GOP yang normal (jarak ke I-frame sebelumnya sekitar 50 frame). Bila jaraknya
berbeda kurang dari 20% dari median GOP, aturan Bab 3 tidak menandainya sebagai anomali,
sehingga video lolos walaupun Lapis 1 (dPTS) sudah menemukan loncatan.

Untuk tiap video C, skrip ini:
  1. mencari loncatan dPTS terbesar (= titik potongan),
  2. mencari I-frame pertama pada/sesudah titik potongan dan I-frame sebelumnya,
  3. menghitung jarak antar keduanya (dalam frame) dan deviasinya terhadap median GOP,
  4. memprediksi hasil Lapis 2 dari deviasi itu, lalu membandingkannya dengan hasil nyata.

Pemakaian:
  python diagnosis_gop.py --csv-dir csv_semua --hasil hasil_semua\\hasil_analisis.csv ^
         --gt ground_truth.csv --out hasil_semua
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 0.20  # toleransi deviasi GOP yang sama dengan analisis_frame_dropping.py


def diagnosa(df):
    t = df["pts_time"].to_numpy()
    d = np.diff(t)
    i = int(np.argmax(d))                      # loncatan terbesar = titik potongan
    m = i + 1                                  # indeks frame pertama sesudah potongan
    ik = np.where(df["key_frame"].to_numpy() == 1)[0]
    if len(ik) < 3:
        return None
    med = float(np.median(np.diff(ik)))
    pos = int(np.searchsorted(ik, m))          # I-frame pertama pada/sesudah potongan
    if pos == 0 or pos >= len(ik):
        return None
    paksa, sebelum = int(ik[pos]), int(ik[pos - 1])
    interval = paksa - sebelum
    return {
        "loncatan_dtk": round(float(d[i]), 2),
        "frame_sebelum_potongan": m,
        "sisa_bagi_GOP": int(m % med),
        "I_paksa_dari_potongan": paksa - m,
        "interval_I": interval,
        "deviasi_pct": round(100 * abs(interval - med) / med, 1),
        "gop_median": med,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", default="csv_semua")
    ap.add_argument("--hasil", default="hasil_semua/hasil_analisis.csv")
    ap.add_argument("--gt", default="ground_truth.csv")
    ap.add_argument("--out", default="hasil_semua")
    a = ap.parse_args()

    hasil = pd.read_csv(a.hasil)
    gt = pd.read_csv(a.gt)
    gt = gt[gt["kelompok"] == "C"]

    baris = []
    for _, g in gt.iterrows():
        f = g["file"]
        p = Path(a.csv_dir) / f"{f}.csv"
        if not p.exists():
            continue
        r = diagnosa(pd.read_csv(p))
        if r is None:
            continue
        h = hasil[hasil["file"] == f]
        nyata = "TERDETEKSI" if len(h) and h.iloc[0]["klasifikasi"] == "MANIPULATIF" else "LOLOS"
        prediksi = "TERDETEKSI" if r["deviasi_pct"] > 100 * TOL else "LOLOS"
        baris.append({
            "file": f, "sumber": g["jenis_sumber"], "durasi_dtk": g["durasi_hapus"], "posisi": g["posisi"],
            **r, "prediksi_GOP": prediksi, "hasil_nyata": nyata,
            "cocok": "ya" if prediksi == nyata else "TIDAK",
        })

    tabel = pd.DataFrame(baris)
    kolom = ["file", "sumber", "durasi_dtk", "posisi", "frame_sebelum_potongan", "sisa_bagi_GOP",
             "interval_I", "deviasi_pct", "prediksi_GOP", "hasil_nyata", "cocok"]
    print(tabel[kolom].to_string(index=False))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tabel.to_csv(out / "diagnosis_gop.csv", index=False)

    n = len(tabel)
    cocok = int((tabel["cocok"] == "ya").sum())
    lolos = tabel[tabel["hasil_nyata"] == "LOLOS"]
    print(f"\nPrediksi dari jarak I-frame cocok dengan hasil nyata: {cocok} dari {n} video.")
    print(f"Video yang lolos: {len(lolos)}; dari itu, yang jarak I-frame-nya dalam toleransi 20%: "
          f"{int((lolos['deviasi_pct'] <= 100 * TOL).sum())}.")
    if len(lolos):
        sisa = sorted(set(lolos["sisa_bagi_GOP"].tolist()))
        print(f"Sisa (frame sebelum potongan mod median GOP) pada video yang lolos: {sisa}")
    print(f"\nTersimpan: {out / 'diagnosis_gop.csv'}")


if __name__ == "__main__":
    main()
