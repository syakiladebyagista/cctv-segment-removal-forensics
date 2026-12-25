#!/usr/bin/env python3
"""Eksperimen tambahan. Taruh di C:\\TA (satu folder dengan analisis_frame_dropping.py).
  python kontrol_tambahan.py --sumber FOLDER_BERISI_A01_SAMPAI_A10_MP4
Semua keluaran masuk ke folder 'tambahan'; data lama tidak diubah.
  K-xx = re-encode TANPA pemotongan (kontrol)
  R-xx = segmen dibuang, garis waktu dibuat ulang (metode concat)"""
import argparse, subprocess
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import analisis_frame_dropping as m

ap = argparse.ArgumentParser(); ap.add_argument("--sumber", required=True); a = ap.parse_args()
src, out = Path(a.sumber), Path("tambahan")
vid, csv = out / "video", out / "csv"
vid.mkdir(parents=True, exist_ok=True); csv.mkdir(exist_ok=True)
hilang = [f"A{i:02d}.mp4" for i in range(1, 11) if not (src / f"A{i:02d}.mp4").exists()]
if hilang: raise SystemExit(f"Tidak ditemukan di {src}: {hilang}")

for i in range(1, 11):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src / f"A{i:02d}.mp4"), "-an",
                    "-fps_mode", "passthrough", *m._enc_opts(), str(vid / f"K-{i:02d}.mp4")], check=True)
    print(f"K-{i:02d} selesai")

# 12 kombinasi yang sama dengan C-01..C-12
for n, c in enumerate(m.buat_pemetaan()[:12], 1):
    m.cmd_manipulasi(SimpleNamespace(video=str(src / f"{c['sumber']}.mp4"), id=f"R-{n:02d}", jenis="CFR",
        durasi=c["durasi_hapus"], posisi=c["posisi"], metode="concat", out_dir=str(vid),
        gt=str(out / "ground_truth_tambahan.csv")))

rows = []
for v in sorted(vid.glob("[KR]-*.mp4")):
    df = m.ffprobe_frames(v); df.to_csv(csv / f"{v.stem}.csv", index=False)
    rows.append({"file": v.stem, **m.analisis_df(df)[0]})
h = pd.DataFrame(rows); h.to_csv(out / "hasil_tambahan.csv", index=False)
print(h[["file", "n_anom_pts", "n_anom_gop", "klasifikasi"]].to_string(index=False))
