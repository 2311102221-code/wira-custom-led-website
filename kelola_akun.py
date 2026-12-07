"""Alat baris perintah untuk mengelola akun owner/admin Wira Custom LED.

Pemakaian (jalankan dari folder proyek):
    python kelola_akun.py daftar                 -> lihat semua akun (owner, admin, pelanggan)
    python kelola_akun.py buat owner             -> buat akun owner baru
    python kelola_akun.py buat admin             -> buat akun admin baru
    python kelola_akun.py buat user              -> buat akun pelanggan baru
    python kelola_akun.py reset-password EMAIL   -> ganti password sebuah akun
    python kelola_akun.py nonaktifkan-demo       -> matikan akun contoh (@wira.local)

Password diketik tersembunyi (tidak tampil di layar) dan disimpan dalam bentuk hash.
"""
import getpass
import os
import sqlite3
import sys

from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE_DIR, "wira.db")
sys.path.insert(0, BASE_DIR)
from app import EMAIL_RE, validate_password_strength  # noqa: E402  (juga memastikan skema DB siap)

DEMO_EMAILS = ("owner@wira.local", "admin@wira.local", "user@wira.local")


def conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def ask_password():
    while True:
        pw = getpass.getpass("Password (min. 8 karakter, huruf + angka; tidak tampil saat diketik): ")
        try:
            validate_password_strength(pw)
        except ValueError as exc:
            print("  ✗", exc)
            continue
        if getpass.getpass("Ulangi password: ") != pw:
            print("  ✗ Password tidak sama, ulangi.")
            continue
        return pw


def cmd_daftar():
    c = conn()
    rows = c.execute("SELECT id,nama,email,role,status FROM users ORDER BY CASE role WHEN 'owner' THEN 0 WHEN 'admin' THEN 1 ELSE 2 END,id").fetchall()
    c.close()
    print(f"{'ID':>3}  {'Peran':9}  {'Status':8}  {'Email':32}  Nama")
    for r in rows:
        demo = "  (akun contoh)" if r["email"] in DEMO_EMAILS else ""
        peran = "pelanggan" if r["role"] == "user" else r["role"]
        print(f"{r['id']:>3}  {peran:9}  {r['status']:8}  {r['email']:32}  {r['nama']}{demo}")


def cmd_buat(role):
    if role not in ("owner", "admin", "user"):
        sys.exit("Peran harus 'owner', 'admin', atau 'user' (pelanggan).")
    print(f"== Buat akun {role} ==")
    nama = input("Nama lengkap: ").strip()
    email = input("Email: ").strip().lower()
    no_hp = input("No. HP/WhatsApp (boleh kosong): ").strip()
    if not nama or not EMAIL_RE.match(email):
        sys.exit("✗ Nama wajib diisi dan email harus valid.")
    c = conn()
    if c.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
        c.close()
        sys.exit("✗ Email sudah terdaftar. Gunakan 'reset-password' bila lupa password.")
    pw = ask_password()
    c.execute("INSERT INTO users(nama,email,no_hp,password_hash,role,status) VALUES(?,?,?,?,?,'aktif')",
              (nama, email, no_hp, generate_password_hash(pw), role))
    c.commit()
    c.close()
    print(f"✓ Akun {role} '{email}' berhasil dibuat. Silakan login di website.")


def cmd_reset(email):
    c = conn()
    u = c.execute("SELECT id,role FROM users WHERE email=?", (email.lower(),)).fetchone()
    if not u:
        c.close()
        sys.exit("✗ Email tidak ditemukan.")
    pw = ask_password()
    c.execute("UPDATE users SET password_hash=?,status='aktif' WHERE id=?", (generate_password_hash(pw), u["id"]))
    c.commit()
    c.close()
    print(f"✓ Password {email} diperbarui.")


def cmd_nonaktifkan_demo():
    c = conn()
    owners = c.execute("SELECT COUNT(*) FROM users WHERE role='owner' AND status='aktif' AND email NOT IN (?,?,?)",
                       DEMO_EMAILS).fetchone()[0]
    if owners == 0:
        c.close()
        sys.exit("✗ Buat dulu akun owner Anda sendiri (python kelola_akun.py buat owner) supaya tidak terkunci.")
    n = c.execute("UPDATE users SET status='nonaktif' WHERE email IN (?,?,?)", DEMO_EMAILS).rowcount
    c.commit()
    c.close()
    print(f"✓ {n} akun contoh dinonaktifkan. Data booking/transaksinya tetap tersimpan.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["daftar"]:
        cmd_daftar()
    elif args[:1] == ["buat"] and len(args) == 2:
        cmd_buat(args[1])
    elif args[:1] == ["reset-password"] and len(args) == 2:
        cmd_reset(args[1])
    elif args[:1] == ["nonaktifkan-demo"]:
        cmd_nonaktifkan_demo()
    else:
        print(__doc__)
