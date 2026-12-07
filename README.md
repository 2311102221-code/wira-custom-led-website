# Wira Custom LED — Web App

Aplikasi Flask + SQLite untuk website bengkel Wira Custom LED. Antarmuka Bootstrap 5, jQuery untuk sentuhan interaksi, autentikasi role, booking, katalog, rekomendasi TF-IDF, chatbot FAQ, dan panel operasional.

## Menjalankan di Windows / VS Code

1. Ekstrak ZIP ini, lalu buka folder `wira_custom_website` di VS Code.
2. Buka **Terminal → New Terminal**.
3. Buat virtual environment (disarankan Python 3.10 atau lebih baru):
   ```bash
   py -m venv .venv
   ```
4. Aktifkan:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   Jika PowerShell memblokir aktivasi, gunakan Command Prompt:
   ```bat
   .venv\Scripts\activate.bat
   ```
5. Instal paket:
   ```bash
   python -m pip install -r requirements.txt
   ```
6. Jalankan:
   ```bash
   python app.py
   ```
7. Buka browser ke **http://127.0.0.1:5000**

Hentikan server dengan `Ctrl + C` pada terminal.

### Membuka dari HP di jaringan Wi-Fi yang sama

1. Pastikan HP dan komputer tersambung ke jaringan Wi-Fi yang sama.
2. Cari alamat IPv4 komputer dengan perintah `ipconfig` di Command Prompt (bagian **Wireless LAN adapter Wi-Fi**).
3. Buka `http://<alamat-ipv4-komputer>:5000` dari browser HP, misalnya `http://192.168.1.10:5000`.
4. Jika tidak tersambung, periksa izin Windows Firewall untuk Python pada jaringan privat. Gunakan jaringan privat tepercaya; jangan membuka server pengembangan ini ke internet atau Wi-Fi publik.

## Mengaktifkan API Wira Assistant

Chat AI menggunakan endpoint chat completions yang kompatibel dengan OpenAI. Sebelum menjalankan server:

1. Salin `.env.example` menjadi `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Buka `.env`, lalu isi `AI_API_KEY` dengan API key milik Anda. Sesuaikan `AI_API_BASE` dan `AI_MODEL` jika penyedia API Anda menggunakan endpoint atau nama model yang berbeda.
3. Simpan file dan mulai ulang server agar konfigurasi terbaca.

Jangan kirim API key lewat chat atau commit file `.env`. Tanpa API key, chat tetap aktif dalam mode FAQ lokal untuk pertanyaan sapaan, katalog/harga layanan, lokasi, jam buka, estimasi pengerjaan, dan garansi; pertanyaan lain diarahkan ke WhatsApp.

## Akun awal untuk pengujian lokal

| Peran | Email | Password |
|---|---|---|
| Owner | owner@wira.local | OwnerWira123! |
| Admin | admin@wira.local | AdminWira123! |
| Pelanggan | user@wira.local | UserWira123! |

> ⚠️ **Penting:** akun dan password di atas bersifat publik (tercantum di repositori ini) dan dibuat otomatis saat database baru. Sebelum website dipasang di server/internet, **hapus atau ganti password ketiga akun ini** (`python kelola_akun.py reset-password EMAIL`) dan isi `SECRET_KEY` acak di `.env`. Akun contoh hanya untuk uji coba lokal.

## Fitur yang sudah ada

- Beranda, katalog layanan, filter kategori dan kisaran harga, detail layanan
- Registrasi/login/logout, hashing password, akses berbasis role
- Dashboard pelanggan dan dashboard staf
- Booking kunjungan, cek slot berdasarkan tanggal-jam, status menunggu/diterima/ditolak/jadwal ulang/selesai
- Favorit, ulasan setelah booking selesai dan moderasi
- Rekomendasi produk/paket dari katalog Excel (TF-IDF kata + karakter + ekspansi sinonim, filter kendaraan & budget terima beres)
- Chatbot klasifikasi intent (14 intent) dengan jawaban dari katalog riil, FAQ admin, ambang keyakinan, handoff WhatsApp
- Prediksi jumlah booking 8 minggu ke depan di dashboard owner (Random Forest + fitur lag & kalender)
- Admin: kelola layanan, kendaraan, booking, FAQ, ulasan, data pelanggan, input transaksi
- Owner: kelola admin, laporan transaksi, ekspor CSV yang dapat dibuka di Excel, audit log, ringkasan, panel model ML (metrik, retrain, log chatbot)
- Database SQLite dibuat otomatis ketika aplikasi pertama dijalankan

## Batasan yang perlu diperhatikan

1. **Isi contoh katalog, kendaraan, harga, akun, dan FAQ adalah data awal untuk demonstrasi pengembangan.** Cocokkan nama layanan, harga, durasi, garansi, jam buka, kompatibilitas dan foto dengan mitra Wira Custom sebelum publikasi.
2. Foto galeri hasil pekerjaan belum diisi karena dokumentasi mitra tidak ada pada bahan yang diberikan. Jangan mengklaim gambar stok sebagai hasil pengerjaan bengkel.
3. Skor kecocokan rekomendasi adalah kemiripan teks, bukan validasi teknis. Precision@K/NDCG dihitung pada 30 skenario uji yang dilabel developer, belum dari pengujian pengguna.
4. Data latih chatbot dan riwayat booking untuk prediksi adalah **simulasi** (lihat bagian Machine Learning). Metriknya membuktikan pipeline bekerja, belum kinerja pada pelanggan nyata.
5. API chat-completions (opsional, via `.env`) hanya dipakai untuk pertanyaan yang tidak dipahami model intent.
6. Booking saat ini memblokir slot tanggal-jam yang telah aktif secara sederhana. Penyesuaian kapasitas per bay, jam operasional, transaksi ganda, serta mekanisme notifikasi WhatsApp/email perlu konfirmasi proses bisnis.
7. Transaksi saat booking ditandai selesai otomatis memakai harga minimum layanan sebagai nominal awal. Koreksi nilai aktual dilakukan melalui input transaksi; untuk operasional nyata, tambahkan rekonsiliasi agar tidak terjadi pencatatan ganda.
8. Untuk produksi: gunakan HTTPS, CSRF protection, pembatasan percobaan login, reset password, validasi server yang lebih lengkap, backup database, pengelolaan rahasia environment, logging dan kebijakan privasi. Jangan gunakan Flask debug server sebagai hosting produksi.
9. Bootstrap, jQuery, dan font eksternal memakai CDN sehingga butuh internet.

## Machine Learning

| Komponen | Lokasi di website | Algoritma | Hasil uji |
|---|---|---|---|
| Rekomendasi | `/rekomendasi` | TF-IDF kata + karakter + ekspansi sinonim, cosine similarity | NDCG@5 0,887 · Recall@5 0,82 (baseline acak 0,13) |
| Chatbot | `/chat` | TF-IDF + Logistic Regression, klasifikasi 14 intent | Akurasi 96% pada 75 pertanyaan uji manual |
| Prediksi booking | Dashboard owner & `/owner/model` | Random Forest + fitur lag & kalender | MAPE 18,1% (baseline terbaik 20,1%) |

**Struktur**
- `dataset/*.xlsx`: katalog riil bengkel (produk, tarif jasa, paket). File ini **tidak diunggah ke GitHub** karena berisi harga modal dan margin mitra. Bila tidak ada, aplikasi otomatis memakai `dataset/publik/*.xlsx`, yaitu salinan yang sama dengan kolom modal/margin diisi 0. 17 jasa otomatis diimpor ke tabel `services` saat aplikasi pertama jalan.
- `dataset/generated/`: **data simulasi** (pertanyaan chatbot, skenario uji rekomendasi, riwayat booking 2024–2026), dibangkitkan oleh `ml/synthetic.py` dengan seed tetap.
- `ml/`: kode ML (`catalog`, `text`, `recommender`, `chatbot`, `forecast`, `train`, `service`).
- `models/`: model terlatih (`.joblib`) + `metrics.json` + `forecast.json`, dibaca website.
- `notebooks/ML_Wira_Custom_EDA_Training_Evaluasi.ipynb` (+ versi `.html`): EDA, training, evaluasi, untuk lampiran laporan.

**Melatih ulang**
- Dari website: login owner → Model ML → **Latih ulang sekarang**. Booking riil dari aplikasi ikut dipakai untuk prediksi.
- Dari terminal: `python -m ml.train`
- Membangkitkan ulang data simulasi: `python -m ml.synthetic`
- Menjalankan notebook: `pip install -r requirements-notebook.txt` lalu `jupyter notebook notebooks/`

**Mengganti data simulasi dengan data riil:** isi file di `dataset/generated/` dengan format kolom yang sama (misal `booking_history.csv`: `tanggal,kode_jasa,lini,kendaraan,nilai_jasa`), lalu latih ulang. Pertanyaan pelanggan yang tidak dipahami model tersimpan di tabel `chat_logs` dan tampil di halaman Model ML sebagai bahan data latih baru.

## Sebelum presentasi / serah tugas

- Isi katalog harga dan foto aktual yang sudah disetujui mitra.
- Tes registrasi, booking, perubahan status, favorit, ulasan, dashboard ketiga role, rekomendasi, chatbot, dan ekspor.
- Catat hasil uji dan minta feedback pemilik/pengguna.
- Jelaskan bagian yang telah berjalan dan bagian pengembangan lanjutan secara jujur.
