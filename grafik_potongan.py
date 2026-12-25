#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grafik_potongan.py
Membuat satu gambar berisi dua panel yang memperlihatkan I-frame di sekitar titik potongan:
satu video manipulatif yang TERDETEKSI dan satu yang LOLOS dari Lapis 2 (GOP).

Garis hijau  = I-frame (angka di atasnya = jarak ke I-frame sebelumnya, dalam frame)
Garis oranye = I-frame pertama sesudah potongan (yang dipaksa muncul oleh penyambungan)
Area merah   = bagian video yang dibuang

Pemakaian:
  python grafik_potongan.py --csv-dir csv_semua --hasil hasil_semua\\hasil_analisis.csv ^
         --terdeteksi C-02 --lolos C-01 --out hasil_semua
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def panel(ax, df, nama, status, gop_normal):
    t = df["pts_time"].to_numpy()
    d = np.diff(t)
    i = int(np.argmax(d))
    t_awal, t_akhir = float(t[i]), float(t[i + 1])
    m = i + 1
    ik = np.where(df["key_frame"].to_numpy() == 1)[0]
    pos = int(np.searchsorted(ik, m))
    paksa = int(ik[pos])
    kiri, kanan = t_awal - 12.0, t_akhir + 9.0

    ax.axvspan(t_awal, t_akhir, color="#c0392b", alpha=0.15)
    ax.text((t_awal + t_akhir) / 2, 0.5, f"dibuang\n{t_akhir - t_awal:.0f} dtk", ha="center", va="center",
            color="#c0392b", fontsize=9)

    for k in range(1, len(ik)):
        tk = float(t[ik[k]])
        if not (kiri <= tk <= kanan):
            continue
        iv = int(ik[k] - ik[k - 1])
        paksa_ini = ik[k] == paksa
        warna = "#e67e22" if paksa_ini else "#2e8b57"
        ax.axvline(tk, ymin=0.05, ymax=0.78, color=warna, lw=3.0 if paksa_ini else 1.6)
        ax.text(tk, 0.83, f"{iv}", ha="center", va="bottom", fontsize=9, color=warna,
                fontweight="bold" if paksa_ini else "normal")

    ax.set_xlim(kiri, kanan)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("waktu (detik)")
    ax.set_title(f"{nama}: {status}", fontsize=11, loc="left", fontweight="bold")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", default="csv_semua")
    ap.add_argument("--hasil", default="hasil_semua/hasil_analisis.csv")
    ap.add_argument("--terdeteksi", default="C-02")
    ap.add_argument("--lolos", default="C-01")
    ap.add_argument("--out", default="hasil_semua")
    a = ap.parse_args()

    hasil = pd.read_csv(a.hasil).set_index("file")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2))
    for ax, nama, ket in [(axes[0], a.terdeteksi, "TERDETEKSI (I-frame janggal di titik potongan)"),
                          (axes[1], a.lolos, "LOLOS (I-frame jatuh tepat pada jadwal GOP)")]:
        df = pd.read_csv(Path(a.csv_dir) / f"{nama}.csv")
        kelas = hasil.loc[nama, "klasifikasi"] if nama in hasil.index else "?"
        panel(ax, df, nama, f"{ket} | klasifikasi: {kelas}", None)
    fig.suptitle("I-frame di sekitar titik potongan (angka = jarak ke I-frame sebelumnya, dalam frame; jadwal normal = 50)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "grafik_potongan.png"
    fig.savefig(p, dpi=140)
    print(f"Tersimpan: {p}")


if __name__ == "__main__":
    main()
