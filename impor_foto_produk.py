"""Impor banyak foto produk/paket sekaligus dari folder.

Cara pakai:
1. Taruh foto di folder  dataset/foto_produk/
2. Beri nama file sesuai KODE produk/paket, misalnya:
       SKU-BLD-001.jpg      PKT-005.png      SKT-CRB-002.webp
   (huruf besar/kecil bebas; format .jpg .jpeg .png .webp; maks 5 MB)
3. Jalankan dari folder proyek:
       python impor_foto_produk.py
   Tambahkan --timpa untuk mengganti foto yang sudah ada.

Foto disalin ke static/uploads/produk/ lalu dihubungkan ke produk di database.
"""
import os
import shutil
import sqlite3
import sys
import uuid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE_DIR, "wira.db")
SRC = os.path.join(BASE_DIR, "dataset", "foto_produk")
DEST = os.path.join(BASE_DIR, "static", "uploads", "produk")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_BYTES = 5 * 1024 * 1024


def main(overwrite=False):
    os.makedirs(SRC, exist_ok=True)
    os.makedirs(DEST, exist_ok=True)
    files = [f for f in sorted(os.listdir(SRC)) if os.path.splitext(f)[1].lower() in EXTS]
    if not files:
        print(f"Belum ada foto di {SRC}\nTaruh foto bernama sesuai kode produk (mis. SKU-BLD-001.jpg), lalu jalankan lagi.")
        return
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    done = skipped = unknown = 0
    for name in files:
        kode, ext = os.path.splitext(name)
        kode = kode.strip().upper()
        path = os.path.join(SRC, name)
        if os.path.getsize(path) > MAX_BYTES:
            print(f"  ✗ {name}: lebih dari 5 MB, perkecil dulu ukurannya")
            skipped += 1
            continue
        for table in ("products", "packages"):
            row = c.execute(f"SELECT id,photo FROM {table} WHERE UPPER(kode)=?", (kode,)).fetchone()
            if row:
                break
        if not row:
            print(f"  ? {name}: kode {kode} tidak ditemukan di produk/paket")
            unknown += 1
            continue
        if row["photo"] and not overwrite:
            print(f"  - {name}: {kode} sudah punya foto (pakai --timpa untuk mengganti)")
            skipped += 1
            continue
        new_name = f"{uuid.uuid4().hex}{ext.lower()}"
        shutil.copyfile(path, os.path.join(DEST, new_name))
        if row["photo"] and row["photo"].startswith("uploads/"):
            old = os.path.join(BASE_DIR, "static", row["photo"])
            if os.path.isfile(old):
                os.remove(old)
        c.execute(f"UPDATE {table} SET photo=? WHERE id=?", (f"uploads/produk/{new_name}", row["id"]))
        print(f"  ✓ {name} -> {kode}")
        done += 1
    c.commit()
    c.close()
    print(f"\nSelesai: {done} foto dipasang, {skipped} dilewati, {unknown} kode tidak dikenal.")
    if done:
        print("Muat ulang (restart) server agar chatbot & rekomendasi ikut memakai data terbaru.")


if __name__ == "__main__":
    main(overwrite="--timpa" in sys.argv)
