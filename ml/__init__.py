"""Modul machine learning Wira Custom LED.

Isi paket:
- catalog     : membaca dataset Excel (katalog lampu & skotlet) menjadi DataFrame rapi.
- synthetic   : membangkitkan dataset simulasi (pertanyaan chatbot & riwayat booking).
- text        : normalisasi teks Bahasa Indonesia informal (singkatan, slang).
- recommender : sistem rekomendasi content-based (TF-IDF + cosine similarity).
- chatbot     : klasifikasi intent pertanyaan pelanggan + penyusun jawaban.
- forecast    : prediksi jumlah booking per minggu.
- train       : pipeline pelatihan & evaluasi semua model (python -m ml.train).
- service     : pemuat model yang dipakai aplikasi Flask.
"""
