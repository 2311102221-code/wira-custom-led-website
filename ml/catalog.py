"""Membaca dataset Excel katalog Wira Custom menjadi tabel yang seragam.

Sumber data (folder ``dataset/``):
- ``Data lampu terbaru.xlsx``  : katalog produk lampu, tarif jasa pasang, paket bundling.
- ``Data skotlet.xlsx``        : katalog skotlet/wrapping, tarif jasa wrapping, paket wrapping.

Hasil utama:
- ``products``  : 1 baris per produk (SKU) dari kedua file.
- ``services``  : 1 baris per jasa pemasangan (kode SRV-*).
- ``packages``  : 1 baris per paket bundling (kode PKT-*).
- ``items``     : gabungan produk + paket yang siap direkomendasikan (harga terima beres).
"""
import os
import re

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAMPU_FILE = "Data lampu terbaru.xlsx"
SKOTLET_FILE = "Data skotlet.xlsx"
# Data asli mitra (berisi harga modal) hanya ada di komputer pengembang dan tidak diunggah ke GitHub.
# Bila tidak ada, dipakai salinan publik di dataset/publik yang kolom modal/margin-nya sudah dikosongkan.
_PRIVATE_DIR = os.path.join(BASE_DIR, "dataset")
_PUBLIC_DIR = os.path.join(_PRIVATE_DIR, "publik")
DATASET_DIR = _PRIVATE_DIR if os.path.exists(os.path.join(_PRIVATE_DIR, LAMPU_FILE)) else _PUBLIC_DIR


def _read_table(path, sheet):
    """Ambil tabel bernomor dari sheet: header = baris yang kolom pertamanya 'No',
    data = baris berikutnya selama kolom 'No' berupa angka."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    header_idx = next(i for i, v in raw[0].items() if str(v).strip() == "No")
    header = [str(h).strip() for h in raw.iloc[header_idx]]
    rows = []
    for _, row in raw.iloc[header_idx + 1:].iterrows():
        if not isinstance(row[0], (int, float)) or pd.isna(row[0]):
            break
        rows.append(list(row))
    df = pd.DataFrame(rows, columns=header)
    return df.loc[:, [c for c in df.columns if c != "nan"]]


def _vehicle_flags(*texts):
    joined = " ".join(str(t) for t in texts if t is not None).lower()
    motor = "motor" in joined
    mobil = "mobil" in joined or "truk" in joined or "pick up" in joined
    if not motor and not mobil:
        motor = mobil = True
    return motor, mobil


def _kendaraan_label(motor, mobil):
    if motor and mobil:
        return "Motor & Mobil"
    return "Motor" if motor else "Mobil"


def load_services(dataset_dir=DATASET_DIR):
    lampu = _read_table(os.path.join(dataset_dir, LAMPU_FILE), "Tarif Jasa Pasang")
    lampu = lampu.rename(columns={"Nama Layanan Pemasangan": "nama", "Keterangan Teknis & SOP": "keterangan"})
    lampu["lini"] = "Lampu"
    skot = _read_table(os.path.join(dataset_dir, SKOTLET_FILE), "Tarif Jasa Wrapping")
    skot = skot.rename(columns={"Jenis Layanan Pemasangan": "nama", "Keterangan Teknis & Kebutuhan Bahan": "keterangan"})
    skot["lini"] = "Skotlet"
    df = pd.concat([lampu, skot], ignore_index=True)
    df = df.rename(columns={
        "Kode Jasa": "kode", "Kendaraan": "kendaraan", "Estimasi Waktu": "waktu",
        "Tarif Min (Rp)": "tarif_min", "Tarif Max (Rp)": "tarif_max", "Tarif Standar Aplikasi (Rp)": "tarif_standar",
    })
    for col in ("tarif_min", "tarif_max", "tarif_standar"):
        df[col] = df[col].astype(int)
    return df[["kode", "lini", "nama", "kendaraan", "waktu", "tarif_min", "tarif_max", "tarif_standar", "keterangan"]]


def load_products(dataset_dir=DATASET_DIR):
    lampu = _read_table(os.path.join(dataset_dir, LAMPU_FILE), "Master Katalog Produk")
    lampu = lampu.rename(columns={
        "Kode Produk": "kode", "Kategori": "kategori", "Peruntukan": "peruntukan",
        "Nama Produk / Varian": "nama", "Soket / Spesifikasi": "spesifikasi", "Satuan": "satuan",
    })
    lampu["merk"] = ""
    lampu["catatan"] = ""
    lampu["lini"] = "Lampu"
    skot = _read_table(os.path.join(dataset_dir, SKOTLET_FILE), "Master Katalog Skotlet")
    skot = skot.rename(columns={
        "Kode SKU": "kode", "Kategori Skotlet": "kategori", "Merk / Seri": "merk",
        "Nama Produk / Varian Warna": "nama", "Ukuran Potong / Satuan": "satuan",
        "Peruntukan": "peruntukan", "Catatan Penggunaan": "catatan", "Harga Jual Bahan (Rp)": "Harga Jual Unit (Rp)",
    })
    skot["spesifikasi"] = skot["satuan"]
    skot["lini"] = "Skotlet"
    df = pd.concat([lampu, skot], ignore_index=True)
    df = df.rename(columns={
        "Stok Awal": "stok", "Harga Modal (Rp)": "harga_modal", "Harga Jual Unit (Rp)": "harga_jual",
        "Kode Jasa": "kode_jasa", "Est. Jasa Pasang (Rp)": "jasa", "Est. Waktu Pasang": "waktu",
    })
    for col in ("stok", "harga_modal", "harga_jual", "jasa"):
        df[col] = df[col].fillna(0).astype(int)
    # Kolom margin di Excel masih kosong, jadi dihitung ulang di sini.
    df["margin"] = df["harga_jual"] - df["harga_modal"]
    df["margin_pct"] = (df["margin"] / df["harga_jual"] * 100).round(1)
    df["total"] = df["harga_jual"] + df["jasa"]
    services = load_services(dataset_dir).set_index("kode")
    def flags_for(r):
        text = f"{r.peruntukan} {r.nama}".lower()
        if r.lini == "Skotlet" and not any(w in text for w in ("motor", "mobil", "truk", "pick up", "moge")):
            # Peruntukan tidak menyebut kendaraan -> ikuti kendaraan pada tarif jasanya.
            return _vehicle_flags(services["kendaraan"].get(r.kode_jasa, ""))
        return _vehicle_flags(text.replace("moge", "motor"))

    flags = [flags_for(r) for r in df.itertuples()]
    df["motor"] = [f[0] for f in flags]
    df["mobil"] = [f[1] for f in flags]
    df["kendaraan"] = [_kendaraan_label(*f) for f in flags]
    cols = ["kode", "lini", "kategori", "nama", "merk", "spesifikasi", "peruntukan", "satuan", "catatan", "stok",
            "harga_modal", "harga_jual", "margin", "margin_pct", "kode_jasa", "jasa", "waktu", "total",
            "motor", "mobil", "kendaraan"]
    return df[cols]


def load_packages(dataset_dir=DATASET_DIR):
    lampu = _read_table(os.path.join(dataset_dir, LAMPU_FILE), "Paket Bundling Aplikasi")
    lampu = lampu.rename(columns={"Nama Paket Bundling": "nama", "Komposisi SKU & Jasa": "komposisi",
                                  "Total Modal (Rp)": "modal", "Harga Promo Paket (Rp)": "harga_paket"})
    lampu["lini"] = "Lampu"
    skot = _read_table(os.path.join(dataset_dir, SKOTLET_FILE), "Paket Wrapping & Takaran Bahan")
    skot = skot.rename(columns={"Nama Paket Wrapping": "nama", "Komposisi Bahan & Jasa": "komposisi",
                                "Total Modal Bahan (Rp)": "modal", "Harga Paket Aplikasi (Rp)": "harga_paket"})
    skot["lini"] = "Skotlet"
    df = pd.concat([lampu, skot], ignore_index=True)
    df = df.rename(columns={"Kode Paket": "kode", "Kendaraan": "kendaraan", "Rincian Isi Paket": "rincian",
                            "Rincian Takaran Bahan": "rincian_bahan", "Estimasi Pengerjaan": "waktu",
                            "Harga Normal (Rp)": "harga_normal"})
    df["rincian"] = df["rincian"].fillna(df.get("rincian_bahan"))
    for col in ("modal", "harga_normal", "harga_paket"):
        df[col] = df[col].astype(int)
    df["kode_jasa"] = df["komposisi"].map(lambda s: (re.findall(r"SRV-[A-Z0-9-]+", str(s)) or [""])[-1])
    return df[["kode", "lini", "nama", "kendaraan", "komposisi", "rincian", "waktu", "modal",
               "harga_normal", "harga_paket", "kode_jasa"]]


def build_items(dataset_dir=DATASET_DIR):
    """Gabungkan produk + paket (dari Excel) menjadi daftar item yang bisa direkomendasikan.

    Harga yang dibandingkan dengan budget adalah harga *terima beres*
    (barang + jasa pasang) karena itulah yang dibayar pelanggan.
    """
    return items_from_frames(load_products(dataset_dir), load_packages(dataset_dir))


def load_from_db(db_path):
    """Produk & paket AKTIF dari database aplikasi (sudah termasuk perubahan admin).
    Mengembalikan (products, packages) atau None bila tabel belum ada/kosong."""
    import sqlite3
    try:
        c = sqlite3.connect(db_path)
        p = pd.read_sql_query("SELECT * FROM products WHERE status='aktif'", c)
        k = pd.read_sql_query("SELECT * FROM packages WHERE status='aktif'", c)
        c.close()
    except Exception:
        return None
    if p.empty:
        return None
    for df in (p, k):
        for col in ("motor", "mobil"):
            df[col] = df[col].astype(bool)
    p["total"] = p["harga_jual"] + p["jasa"]
    return p, k


def items_from_frames(p, k):
    prod = pd.DataFrame({
        "kode": p["kode"], "tipe": "Produk", "lini": p["lini"], "kategori": p["kategori"], "nama": p["nama"],
        "detail": (p["spesifikasi"].fillna("") + ". " + p["catatan"].fillna("")).str.strip(" ."),
        "peruntukan": p["peruntukan"].fillna(""), "harga_barang": p["harga_jual"], "jasa": p["jasa"],
        "total": p["total"], "waktu": p["waktu"], "kode_jasa": p["kode_jasa"], "stok": p["stok"],
        "motor": p["motor"], "mobil": p["mobil"], "kendaraan": p["kendaraan"],
        "photo": p["photo"] if "photo" in p else "",
    })
    flags = [_vehicle_flags(v) for v in k["kendaraan"]]
    pkg = pd.DataFrame({
        "kode": k["kode"], "tipe": "Paket", "lini": k["lini"],
        "kategori": "Paket " + k["lini"], "nama": k["nama"], "detail": k["rincian"].fillna(""),
        "peruntukan": k["kendaraan"], "harga_barang": k["harga_paket"], "jasa": 0, "total": k["harga_paket"],
        "waktu": k["waktu"], "kode_jasa": k["kode_jasa"], "stok": -1,
        "motor": [f[0] for f in flags], "mobil": [f[1] for f in flags], "kendaraan": k["kendaraan"],
        "photo": k["photo"] if "photo" in k else "",
    })
    items = pd.concat([prod, pkg], ignore_index=True)
    items["detail"] = items["detail"].fillna("")
    items["peruntukan"] = items["peruntukan"].fillna("")
    items["teks"] = (items["nama"] + " " + items["kategori"] + " " + items["detail"] + " " + items["peruntukan"]
                     + " " + items["lini"])
    return items


def load_all(dataset_dir=DATASET_DIR):
    return {
        "products": load_products(dataset_dir),
        "services": load_services(dataset_dir),
        "packages": load_packages(dataset_dir),
        "items": build_items(dataset_dir),
    }
