#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analisis_frame_dropping.py
Alat bantu Tugas Akhir: Deteksi Frame Dropping pada Rekaman CCTV
berbasis analisis Presentation Time Stamp (PTS) dan struktur Group of Picture (GOP).

Sub-perintah (jalankan berurutan):
  versi      -> cetak versi FFmpeg/FFprobe/Python/library (untuk Bab 3.4.2)
  template   -> buat ground_truth.csv (44 baris: A01-A10, B01-B10, C-01..C-24)
  hash       -> hitung SHA-256 semua video (hash_awal / hash_akhir) dan bandingkan
  manipulasi -> buat satu video manipulatif dari satu video sumber + catat ground truth
  ekstrak    -> FFprobe per-frame -> satu CSV per video
  analisis   -> Lapis 1 (dPTS) + Lapis 2 (GOP) + klasifikasi final + grafik
  evaluasi   -> DR, FPR, TAC, boundary condition terhadap ground truth

Contoh alur:
  python analisis_frame_dropping.py versi
  python analisis_frame_dropping.py template --out ground_truth.csv
  python analisis_frame_dropping.py hash original/ --out hash_awal.csv
  python analisis_frame_dropping.py manipulasi original/A01.mp4 --id C-01 --jenis CFR \
         --durasi 10 --posisi tengah --metode select_idr --out-dir manipulatif/ --gt ground_truth.csv
  python analisis_frame_dropping.py ekstrak original/ manipulatif/ --out csv_ffprobe/
  python analisis_frame_dropping.py analisis csv_ffprobe/ --out hasil/
  python analisis_frame_dropping.py evaluasi --hasil hasil/hasil_analisis.csv --gt ground_truth.csv --out hasil/

Aturan yang dipakai (sesuai Bab 3.2.3):
  Lapis 1: anomali dPTS bila dPTS > mean + 3*sigma (distribusi dPTS video itu sendiri).
  Lapis 2: anomali GOP bila interval antar I-frame menyimpang > 20% dari median GOP.
  Klasifikasi: MANIPULATIF  = anomali dPTS + anomali GOP berdekatan (+-2 detik)
               VFR_ALAMI    = anomali dPTS tanpa konfirmasi GOP
               CFR_NORMAL   = tidak ada anomali dPTS
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- parameter
K_SIGMA = 3.0            # threshold = mean + K_SIGMA * sigma
GOP_TOL = 0.20           # toleransi deviasi interval GOP (20%)
JARAK_GABUNG = 2.0       # detik: jarak maksimum anomali dPTS dan GOP agar "berdekatan"
MIN_LONJAKAN = 1.5       # TAMBAHAN: dPTS harus >= 1,5 x median dPTS (lihat catatan di bawah)
EPS = 1e-9
VIDEO_EXT = {".mp4", ".avi"}
DURASI_LIST = [5, 10, 15, 30]
POSISI_LIST = ["awal", "tengah", "akhir"]
MARGIN_TEPI = 10.0       # detik: "awal"/"akhir" = 10 detik dari tepi video (lihat catatan)
GOP_ENCODE = 50          # parameter encode video manipulatif (didokumentasikan di Bab 4.1)
CRF_ENCODE = 23

# CATATAN 1 (MIN_LONJAKAN): pada video CFR, sigma dPTS bisa hampir 0 (hanya pembulatan
# time base), sehingga mean + 3*sigma nyaris sama dengan mean dan jitter kecil ikut
# terhitung anomali. Syarat tambahan "dPTS >= 1,5 x median dPTS" mencegah itu. Ini
# TAMBAHAN di luar rumus Bab 3: kalau dipakai, tulis di Bab 4.1 dan diskusikan dengan dosen.
# Set MIN_LONJAKAN = 0 untuk memakai aturan murni mean + 3*sigma.
#
# CATATAN 2 (posisi): memotong tepat di detik 0 atau di akhir video tidak membuat
# diskontinuitas di dalam video. Karena itu "awal" = segmen dimulai pada detik ke-10,
# "akhir" = segmen berakhir 10 detik sebelum video selesai, "tengah" = di tengah video.


# ================================================================== utilitas
def daftar_video(*folders):
    hasil = []
    for f in folders:
        p = Path(f)
        if p.is_file():
            hasil.append(p)
        else:
            hasil += [q for q in p.rglob("*") if q.suffix.lower() in VIDEO_EXT]
    return sorted(hasil)


def sha256_file(path, blok=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def jalankan(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def durasi_video(path):
    out = jalankan(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip())


# ==================================================================== versi
def cmd_versi(args):
    print("Python   :", platform.python_version())
    for nama, mod in [("pandas", pd), ("numpy", np)]:
        print(f"{nama:9}:", mod.__version__)
    for lib in ["scipy", "matplotlib"]:
        try:
            print(f"{lib:9}:", __import__(lib).__version__)
        except ImportError:
            print(f"{lib:9}: (belum terpasang)")
    for alat in ["ffmpeg", "ffprobe"]:
        try:
            print(f"{alat:9}:", jalankan([alat, "-version"]).splitlines()[0])
        except (OSError, subprocess.CalledProcessError):
            print(f"{alat:9}: TIDAK DITEMUKAN (pasang FFmpeg dan masukkan ke PATH)")


# ================================================================= template
def buat_pemetaan():
    """24 sampel Kelompok C: 4 durasi x 3 posisi x 2 jenis sumber (CFR dari A, VFR dari B)."""
    kombinasi = [(d, p) for d in DURASI_LIST for p in POSISI_LIST]  # 12 kombinasi
    baris, nomor = [], 1
    for jenis, awalan in [("CFR", "A"), ("VFR", "B")]:
        for i, (d, p) in enumerate(kombinasi):
            sumber = f"{awalan}{(i % 10) + 1:02d}"
            baris.append({"file": f"C-{nomor:02d}", "kelompok": "C", "label": "MANIPULATIF",
                          "jenis_sumber": jenis, "sumber": sumber, "durasi_hapus": d,
                          "posisi": p, "t_mulai_hapus": "", "t_akhir_hapus": "",
                          "metode": "", "sha256": ""})
            nomor += 1
    return baris


def cmd_template(args):
    baris = []
    for awalan, kel, jenis in [("A", "A", "CFR"), ("B", "B", "VFR")]:
        for i in range(1, 11):
            baris.append({"file": f"{awalan}{i:02d}", "kelompok": kel, "label": "NORMAL",
                          "jenis_sumber": jenis, "sumber": "", "durasi_hapus": "",
                          "posisi": "", "t_mulai_hapus": "", "t_akhir_hapus": "",
                          "metode": "", "sha256": ""})
    baris += buat_pemetaan()
    out = Path(args.out)
    if out.exists() and not args.timpa:
        sys.exit(f"{out} sudah ada. Pakai --timpa kalau memang mau diganti.")
    pd.DataFrame(baris).to_csv(out, index=False)
    print(f"Template ground truth ditulis: {out} ({len(baris)} baris)")


# ====================================================================== hash
def cmd_hash(args):
    rows = [{"file": p.name, "path": str(p), "sha256": sha256_file(p)}
            for p in daftar_video(*args.sumber)]
    df = pd.DataFrame(rows)
    if args.bandingkan:
        awal = pd.read_csv(args.bandingkan)
        m = awal.merge(df, on="file", how="outer", suffixes=("_awal", "_sekarang"), indicator=True)

        def status(r):
            if r["_merge"] == "left_only":
                return "HILANG"
            if r["_merge"] == "right_only":
                return "BARU"
            return "SAMA" if r["sha256_awal"] == r["sha256_sekarang"] else "BERUBAH"

        m["status"] = m.apply(status, axis=1)
        print(m["status"].value_counts().to_string())
        bermasalah = m[m["status"].isin(["BERUBAH", "HILANG"])]
        if len(bermasalah):
            print("\nFile bermasalah:\n", bermasalah[["file", "status"]].to_string(index=False))
        m.drop(columns="_merge").to_csv(args.out, index=False)
    else:
        df.to_csv(args.out, index=False)
        print(f"{len(df)} file di-hash -> {args.out}")


# ============================================================== manipulasi
def _enc_opts():
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF_ENCODE),
            "-g", str(GOP_ENCODE), "-keyint_min", str(GOP_ENCODE), "-sc_threshold", "0",
            "-pix_fmt", "yuv420p"]


def hitung_segmen(durasi_total, durasi_hapus, posisi):
    if posisi == "awal":
        s = MARGIN_TEPI
    elif posisi == "tengah":
        s = durasi_total / 2 - durasi_hapus / 2
    elif posisi == "akhir":
        s = durasi_total - MARGIN_TEPI - durasi_hapus
    else:
        raise ValueError("posisi harus awal/tengah/akhir")
    e = s + durasi_hapus
    if s < 5 or e > durasi_total - 5:
        raise ValueError(f"Segmen {s:.1f}-{e:.1f} s tidak muat di video {durasi_total:.1f} s "
                         "(sisakan minimal 5 detik di kedua sisi).")
    return s, e


def cmd_manipulasi(args):
    src = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.id}.mp4"
    D = durasi_video(src)
    s, e = hitung_segmen(D, args.durasi, args.posisi)
    cmds = []

    if args.metode in ("select", "select_idr"):
        # 1 kali encode. Frame di segmen dibuang, timestamp frame sisanya DIPERTAHANKAN
        # -> muncul loncatan (gap) pada PTS. select_idr juga memaksa I-frame (IDR) baru
        # pada frame pertama setelah gap -> GOP ikut ter-reset di titik itu.
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an",
               "-vf", f"select='not(between(t,{s:.3f},{e:.3f}))'",
               "-fps_mode", "passthrough"] + _enc_opts()
        if args.metode == "select_idr":
            cmd += ["-force_key_frames", f"expr:gte(t,{e:.3f})*isnan(prev_forced_t)"]
        cmd += [str(out)]
        jalankan(cmd)
        cmds.append(" ".join(cmd))

    elif args.metode == "concat":
        # Dua bagian di-encode terpisah lalu disambung. Garis waktu menjadi kontinu
        # (tidak ada gap PTS), tetapi GOP ter-reset di titik sambungan.
        p1, p2 = out_dir / f"_{args.id}_p1.mp4", out_dir / f"_{args.id}_p2.mp4"
        lst = out_dir / f"_{args.id}_list.txt"
        c1 = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-t", f"{s:.3f}"] + _enc_opts() + [str(p1)]
        c2 = ["ffmpeg", "-y", "-v", "error", "-ss", f"{e:.3f}", "-i", str(src), "-an"] + _enc_opts() + [str(p2)]
        jalankan(c1)
        jalankan(c2)
        lst.write_text(f"file '{p1.resolve()}'\nfile '{p2.resolve()}'\n")
        c3 = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
              "-c", "copy", str(out)]
        jalankan(c3)
        cmds += [" ".join(c) for c in (c1, c2, c3)]
        for tmp in (p1, p2, lst):
            tmp.unlink(missing_ok=True)
    else:
        sys.exit("metode harus select, select_idr, atau concat")

    hs = sha256_file(out)
    print(f"{out.name}: hapus {s:.2f}-{e:.2f} s dari {src.name} (metode {args.metode}); sha256={hs[:12]}...")

    # catat ground truth
    gt_path = Path(args.gt)
    gt = pd.read_csv(gt_path, dtype=str).fillna("") if gt_path.exists() else pd.DataFrame()
    baris = {"file": args.id, "kelompok": "C", "label": "MANIPULATIF", "jenis_sumber": args.jenis,
             "sumber": src.stem, "durasi_hapus": str(args.durasi), "posisi": args.posisi,
             "t_mulai_hapus": f"{s:.3f}", "t_akhir_hapus": f"{e:.3f}",
             "metode": args.metode, "sha256": hs}
    if len(gt) and (gt["file"] == args.id).any():
        for k, v in baris.items():
            gt.loc[gt["file"] == args.id, k] = v
    else:
        gt = pd.concat([gt, pd.DataFrame([baris])], ignore_index=True)
    gt.to_csv(gt_path, index=False)
    (out_dir / f"{args.id}_perintah.txt").write_text("\n".join(cmds) + "\n")


# ================================================================== ekstrak
def ffprobe_frames(video):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
           "-show_entries", "frame=pts_time,best_effort_timestamp_time,pict_type,key_frame,pkt_size,flags",
           "-of", "json", str(video)]
    frames = json.loads(jalankan(cmd)).get("frames", [])
    df = pd.DataFrame(frames)
    for c in ["pts_time", "best_effort_timestamp_time", "key_frame", "pkt_size", "pict_type", "flags"]:
        if c not in df:
            df[c] = np.nan
    df["pts_time"] = pd.to_numeric(df["pts_time"], errors="coerce")
    df["best_effort_timestamp_time"] = pd.to_numeric(df["best_effort_timestamp_time"], errors="coerce")
    df["pts_time"] = df["pts_time"].fillna(df["best_effort_timestamp_time"])
    df = df.dropna(subset=["pts_time"]).sort_values("pts_time", kind="stable").reset_index(drop=True)
    kf = pd.to_numeric(df["key_frame"], errors="coerce")
    if kf.notna().any():
        df["key_frame"] = kf.fillna(0).astype(int)
    elif df["flags"].notna().any():          # FFmpeg baru: penanda keyframe ada di 'flags' (huruf K)
        df["key_frame"] = df["flags"].astype(str).str.contains("K").astype(int)
    else:                                    # cadangan terakhir: pakai tipe frame I
        print("PERINGATAN: field key_frame tidak ada; memakai pict_type == I sebagai pengganti.")
        df["key_frame"] = (df["pict_type"] == "I").astype(int)
    df["pkt_size"] = pd.to_numeric(df["pkt_size"], errors="coerce")
    df.insert(0, "idx", range(len(df)))
    return df[["idx", "pts_time", "best_effort_timestamp_time", "pict_type", "key_frame", "pkt_size"]]


def cmd_ekstrak(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for v in daftar_video(*args.sumber):
        df = ffprobe_frames(v)
        df.to_csv(out / f"{v.stem}.csv", index=False)
        print(f"{v.name}: {len(df)} frame -> {out / (v.stem + '.csv')}")


# ================================================================== analisis
def analisis_df(df):
    t = df["pts_time"].to_numpy()
    n = len(t)
    r = {"n_frame": n, "durasi_s": round(float(t[-1] - t[0]), 3) if n else 0.0}
    if n < 3:
        r.update(klasifikasi="DATA_KURANG", catatan="frame terlalu sedikit")
        return r, [], []

    d = np.diff(t)
    mu, sigma = float(d.mean()), float(d.std(ddof=0))   # distribusi dPTS video ini
    thr = mu + K_SIGMA * sigma
    syarat_min = MIN_LONJAKAN * float(np.median(d))
    z = (d - mu) / max(sigma, EPS)
    idx_anom = np.where((d > thr) & (d >= syarat_min))[0]
    anomali_pts = [{"t_sebelum": float(t[i]), "t_sesudah": float(t[i + 1]),
                    "dpts": float(d[i]), "z": float(z[i])} for i in idx_anom]

    # Lapis 2: GOP
    ikey = np.where(df["key_frame"].to_numpy() == 1)[0]
    gop_median, anomali_gop = float("nan"), []
    if len(ikey) >= 2:
        interval = np.diff(ikey)                            # ukuran GOP aktual (jumlah frame)
        gop_median = float(np.median(interval))
        for k, iv in enumerate(interval):
            if abs(iv - gop_median) / gop_median > GOP_TOL:
                anomali_gop.append({"t": float(t[ikey[k + 1]]), "interval": int(iv)})

    # Kombinasi dua lapis
    terkonfirmasi = []
    for a in anomali_pts:
        for g in anomali_gop:
            if min(abs(g["t"] - a["t_sebelum"]), abs(g["t"] - a["t_sesudah"])) <= JARAK_GABUNG:
                terkonfirmasi.append((a, g))
                break

    catatan = ""
    if terkonfirmasi:
        a, g = max(terkonfirmasi, key=lambda x: x[0]["z"])
        klas, t_det, z_det, t_gop = "MANIPULATIF", a["t_sebelum"], a["z"], g["t"]
    elif anomali_pts:
        a = max(anomali_pts, key=lambda x: x["z"])
        klas, t_det, z_det, t_gop = "VFR_ALAMI", a["t_sebelum"], a["z"], float("nan")
    else:
        klas, t_det, z_det, t_gop = "CFR_NORMAL", float("nan"), float("nan"), float("nan")
        if anomali_gop:
            catatan = "anomali GOP tanpa anomali dPTS (tidak dikonfirmasi)"

    r.update(mu_dpts=mu, sigma_dpts=sigma, cv_dpts=sigma / mu if mu else float("nan"),
             threshold=thr, n_anom_pts=len(anomali_pts), z_max=max([a["z"] for a in anomali_pts], default=float("nan")),
             n_iframe=len(ikey), gop_median=gop_median, n_anom_gop=len(anomali_gop),
             n_terkonfirmasi=len(terkonfirmasi), klasifikasi=klas,
             t_deteksi=t_det, z_deteksi=z_det, t_gop_deteksi=t_gop, catatan=catatan)
    return r, anomali_pts, anomali_gop


def gambar(df, r, anomali_pts, anomali_gop, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = df["pts_time"].to_numpy()
    d = np.diff(t)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(t[1:], d, lw=0.8, color="#3a6ea5", label="dPTS")
    if "threshold" in r:
        ax.axhline(r["threshold"], color="#c0392b", ls="--", lw=1, label="threshold (mean+3σ)")
    for a in anomali_pts:
        ax.scatter([a["t_sesudah"]], [a["dpts"]], color="#c0392b", zorder=3, s=25)
    for tk in t[df["key_frame"].to_numpy() == 1]:
        ax.axvline(tk, ymax=0.06, color="#2e8b57", lw=0.8)
    for g in anomali_gop:
        ax.axvline(g["t"], color="#e67e22", lw=1, alpha=0.7)
    ax.set_xlabel("waktu (detik)")
    ax.set_ylabel("dPTS (detik)")
    ax.set_title(f"{Path(path).stem}: {r.get('klasifikasi', '')}  "
                 "(hijau = I-frame, oranye = anomali GOP)", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_analisis(args):
    out = Path(args.out)
    (out / "grafik").mkdir(parents=True, exist_ok=True)
    rows = []
    for csv in sorted(Path(args.csv_dir).glob("*.csv")):
        df = pd.read_csv(csv)
        r, ap, ag = analisis_df(df)
        r = {"file": csv.stem, **r}
        rows.append(r)
        if not args.tanpa_grafik and "threshold" in r:
            gambar(df, r, ap, ag, out / "grafik" / f"{csv.stem}.png")
        # daftar anomali rinci (untuk lampiran)
        if ap:
            pd.DataFrame(ap).to_csv(out / f"anomali_pts_{csv.stem}.csv", index=False)
        if ag:
            pd.DataFrame(ag).to_csv(out / f"anomali_gop_{csv.stem}.csv", index=False)
    hasil = pd.DataFrame(rows)
    hasil.to_csv(out / "hasil_analisis.csv", index=False)
    kolom = [c for c in ["file", "n_frame", "mu_dpts", "sigma_dpts", "n_anom_pts", "gop_median",
                         "n_anom_gop", "klasifikasi", "z_deteksi"] if c in hasil]
    print(hasil[kolom].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nTersimpan: {out / 'hasil_analisis.csv'}")


# ================================================================== evaluasi
def pct(x, n):
    return round(100 * x / n, 1) if n else float("nan")


def cmd_evaluasi(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hasil = pd.read_csv(args.hasil)
    gt = pd.read_csv(args.gt)
    m = gt.merge(hasil, on="file", how="left", suffixes=("", "_h"))
    belum = m[m["klasifikasi"].isna()]["file"].tolist()
    if belum:
        print(f"PERINGATAN: {len(belum)} baris ground truth belum punya hasil analisis "
              f"(dilewati): {', '.join(belum[:8])}{' ...' if len(belum) > 8 else ''}")
    m = m[m["klasifikasi"].notna()].copy()
    m["pred_manip"] = m["klasifikasi"] == "MANIPULATIF"
    m["gt_manip"] = m["label"] == "MANIPULATIF"
    for c in ["durasi_hapus", "t_mulai_hapus", "z_deteksi", "t_deteksi"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")

    metrik = []

    def tambah(nama, grup, nilai, n, target=""):
        metrik.append({"metrik": nama, "kelompok": grup, "nilai": nilai, "n": n, "target": target})

    C = m[m["gt_manip"]]
    tp = C[C["pred_manip"]]
    tambah("DR (%)", "total C", pct(len(tp), len(C)), len(C), ">= 80")
    for d, g in C.groupby("durasi_hapus"):
        tambah("DR (%)", f"durasi {int(d)} dtk", pct(g["pred_manip"].sum(), len(g)), len(g))
    for p, g in C.groupby("posisi"):
        tambah("DR (%)", f"posisi {p}", pct(g["pred_manip"].sum(), len(g)), len(g))
    for j, g in C.groupby("jenis_sumber"):
        tambah("DR (%)", f"sumber {j}", pct(g["pred_manip"].sum(), len(g)), len(g))

    N = m[~m["gt_manip"]]
    tambah("FPR (%)", "total A+B", pct(N["pred_manip"].sum(), len(N)), len(N), "<= 10")
    for k, g in N.groupby("kelompok"):
        tambah("FPR (%)", f"kelompok {k}", pct(g["pred_manip"].sum(), len(g)), len(g))

    if len(tp):
        tambah("TAC: rata-rata z-score", "TP kelompok C", round(tp["z_deteksi"].mean(), 2), len(tp), ">= 5")
        lok = (tp["t_deteksi"] - tp["t_mulai_hapus"]).abs()
        tambah("Lokalisasi: rata-rata selisih (dtk)", "TP kelompok C", round(lok.mean(), 2), int(lok.notna().sum()), "<= 2")
    else:
        tambah("TAC: rata-rata z-score", "TP kelompok C", float("nan"), 0, ">= 5")

    # boundary condition: durasi terkecil dengan DR >= 80%
    dr_durasi = {int(d): g["pred_manip"].mean() * 100 for d, g in C.groupby("durasi_hapus")}
    layak = [d for d, v in sorted(dr_durasi.items()) if v >= 80]
    tambah("Boundary: durasi minimum DR >= 80% (dtk)", "per durasi", layak[0] if layak else "tidak ada", len(dr_durasi))

    tabel = pd.DataFrame(metrik)
    tabel.to_csv(out / "evaluasi.csv", index=False)
    m[["file", "kelompok", "label", "klasifikasi", "jenis_sumber", "durasi_hapus", "posisi",
       "metode", "t_mulai_hapus", "t_deteksi", "z_deteksi"]].to_csv(out / "evaluasi_per_video.csv", index=False)
    print(tabel.to_string(index=False))
    print(f"\nTersimpan: {out / 'evaluasi.csv'} dan {out / 'evaluasi_per_video.csv'}")


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("versi").set_defaults(fn=cmd_versi)

    p = sub.add_parser("template")
    p.add_argument("--out", default="ground_truth.csv")
    p.add_argument("--timpa", action="store_true")
    p.set_defaults(fn=cmd_template)

    p = sub.add_parser("hash")
    p.add_argument("sumber", nargs="+", help="folder atau file video")
    p.add_argument("--out", default="hash_awal.csv")
    p.add_argument("--bandingkan", help="CSV hash awal untuk dibandingkan (hash_akhir)")
    p.set_defaults(fn=cmd_hash)

    p = sub.add_parser("manipulasi")
    p.add_argument("video", help="video sumber (salinan, bukan file asli)")
    p.add_argument("--id", required=True, help="mis. C-01")
    p.add_argument("--jenis", required=True, choices=["CFR", "VFR"])
    p.add_argument("--durasi", required=True, type=int, choices=DURASI_LIST)
    p.add_argument("--posisi", required=True, choices=POSISI_LIST)
    p.add_argument("--metode", default="select_idr", choices=["select", "select_idr", "concat"])
    p.add_argument("--out-dir", default="manipulatif")
    p.add_argument("--gt", default="ground_truth.csv")
    p.set_defaults(fn=cmd_manipulasi)

    p = sub.add_parser("ekstrak")
    p.add_argument("sumber", nargs="+")
    p.add_argument("--out", default="csv_ffprobe")
    p.set_defaults(fn=cmd_ekstrak)

    p = sub.add_parser("analisis")
    p.add_argument("csv_dir")
    p.add_argument("--out", default="hasil")
    p.add_argument("--tanpa-grafik", action="store_true")
    p.set_defaults(fn=cmd_analisis)

    p = sub.add_parser("evaluasi")
    p.add_argument("--hasil", default="hasil/hasil_analisis.csv")
    p.add_argument("--gt", default="ground_truth.csv")
    p.add_argument("--out", default="hasil")
    p.set_defaults(fn=cmd_evaluasi)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
