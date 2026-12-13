# Panduan Hosting — Wira Custom LED

Panduan ini disiapkan sebelum detail hosting dari dosen pembimbing diterima. Pilih **A** bila yang diberikan adalah VPS/server Linux (akses SSH), atau **B** bila berupa shared hosting cPanel dengan menu *Setup Python App*.

## 0. Berkas yang harus dibawa manual (tidak ada di GitHub)

| Berkas | Isi | Catatan |
|---|---|---|
| `wira.db` | Database: akun, katalog, booking, transaksi | Salin dari laptop. Jika tidak dibawa, database baru dibuat otomatis berisi data awal. |
| `.env` | `SECRET_KEY`, API key chatbot (opsional) | Buat baru di server dari `.env.example`. |
| `dataset/*.xlsx` | Katalog asli dengan harga modal | Opsional. Tanpa ini aplikasi memakai `dataset/publik/`. |
| `static/uploads/` | Foto yang diunggah lewat website | Salin seluruh folder. |

Buat `SECRET_KEY` acak:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Isi `.env` di server:

```
SECRET_KEY=<hasil perintah di atas>
BEHIND_PROXY=1
HTTPS=1
```

> `HTTPS=1` hanya diisi setelah sertifikat HTTPS aktif. Bila website masih diakses lewat `http://`, isi `HTTPS=0`, karena cookie login hanya dikirim lewat HTTPS saat `HTTPS=1`.

## A. VPS / server Linux (Ubuntu)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip nginx git
sudo git clone https://github.com/2311102221-code/wira-custom-led-website.git /var/www/wira
cd /var/www/wira
sudo python3 -m venv .venv
sudo .venv/bin/pip install -r requirements-deploy.txt
# salin wira.db, .env, static/uploads/ (dan dataset/*.xlsx) dari laptop, misalnya dengan scp/WinSCP
sudo chown -R www-data:www-data /var/www/wira
sudo cp deploy/wira.service /etc/systemd/system/ && sudo systemctl enable --now wira
sudo cp deploy/nginx-wira.conf /etc/nginx/sites-available/wira
sudo ln -s /etc/nginx/sites-available/wira /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo apt install -y certbot python3-certbot-nginx && sudo certbot --nginx -d wiracustomled.my.id -d www.wiracustomled.my.id
```

Ganti nama domain bila berbeda. Arahkan DNS domain (record **A**) ke alamat IP server sebelum menjalankan `certbot`.

Cek log bila ada masalah: `sudo journalctl -u wira -n 50`.

## B. cPanel (Setup Python App)

1. cPanel → **Setup Python App** → *Create Application*: Python 3.10 atau lebih baru, *Application root* `wira`, *Application URL* domain Anda, *Application startup file* `passenger_wsgi.py`, *Entry point* `application`.
2. Unggah isi repositori (ZIP dari GitHub) ke folder `wira`, ditambah `wira.db`, `.env`, dan `static/uploads/`.
3. Pada halaman aplikasi, isi *Configuration files* `requirements.txt` → **Run Pip Install**.
4. Tambahkan variabel environment `SECRET_KEY`, `BEHIND_PROXY=1`, dan `HTTPS=1` (bila SSL aktif) → **Restart**.
5. Aktifkan SSL gratis lewat menu **SSL/TLS Status** (AutoSSL / Let's Encrypt).

## Sebelum website dibuka untuk umum

- [ ] Matikan akun contoh: `python kelola_akun.py nonaktifkan-demo`
- [ ] Atur kata sandi owner dan admin: `python kelola_akun.py reset-password EMAIL`
- [ ] Login sebagai pelanggan, admin, dan owner; coba booking dari awal sampai selesai.
- [ ] Buka website dari HP lewat data seluler (bukan Wi-Fi yang sama).
- [ ] Unduh salinan `wira.db` secara berkala sebagai cadangan.
