"""Chatbot Wira Assistant berbasis klasifikasi intent.

1. Model (TF-IDF kata + karakter -> classifier) menebak *intent* pertanyaan
   (harga, rekomendasi, lokasi, booking, ...), lengkap dengan tingkat keyakinan.
2. Jawaban disusun dari data riil katalog/jasa/paket dan pengaturan bengkel,
   sehingga angka harga tidak dikarang.
3. Bila keyakinan di bawah ambang, pertanyaan dialihkan ke WhatsApp admin
   (atau ke LLM eksternal jika API key diatur di aplikasi).
"""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .text import detect_lini, detect_vehicle, extract_budget, normalize

INTENT_LABELS = {
    "salam": "Sapaan", "terima_kasih": "Terima kasih", "harga": "Tanya harga", "rekomendasi": "Minta rekomendasi",
    "lokasi": "Lokasi", "jam_buka": "Jam buka", "booking": "Booking", "durasi": "Lama pengerjaan",
    "garansi": "Garansi", "stok": "Ketersediaan stok", "paket_promo": "Paket & promo",
    "pembayaran": "Pembayaran", "keluhan": "Keluhan", "di_luar_layanan": "Di luar layanan",
}
CONFIDENCE_THRESHOLD = 0.40


def _features():
    return FeatureUnion([
        ("kata", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("karakter", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                     sublinear_tf=True)),
    ])


def candidate_models():
    """Kandidat classifier yang dibandingkan saat training."""
    return {
        "Multinomial Naive Bayes": Pipeline([("fitur", _features()), ("clf", MultinomialNB(alpha=0.1))]),
        "Logistic Regression": Pipeline([("fitur", _features()),
                                         ("clf", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))]),
        "Linear SVM (terkalibrasi)": Pipeline([("fitur", _features()),
                                               ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"),
                                                                              cv=3))]),
    }


def predict_intent(model, text):
    proba = model.predict_proba([text])[0]
    i = int(np.argmax(proba))
    return model.classes_[i], float(proba[i])


# ---------------------------------------------------------------------- #
# Penyusun jawaban
# ---------------------------------------------------------------------- #
def rupiah(n):
    return "Rp" + f"{int(n):,}".replace(",", ".")


def _item_line(it):
    if it["tipe"] == "Paket":
        return f"• {it['nama']} — paket terima beres {rupiah(it['total'])} (± {it['waktu']})"
    return (f"• {it['nama']} — barang {rupiah(it['harga_barang'])} + jasa pasang {rupiah(it['jasa'])} "
            f"= {rupiah(it['total'])} (± {it['waktu']})")


class Responder:
    """Menyusun jawaban per intent dari katalog dan pengaturan bengkel."""

    def __init__(self, recommender, services, packages):
        self.rec = recommender
        self.services = services
        self.packages = packages

    def _find(self, text, k=3, min_score=0.12):
        lini = detect_lini(text)
        found = self.rec.recommend(text, kendaraan=detect_vehicle(text), budget=None, k=k, min_score=min_score, lini=lini)
        if not found and lini:  # jangan sampai kosong hanya karena filter lini
            found = self.rec.recommend(text, kendaraan=detect_vehicle(text), budget=None, k=k, min_score=min_score)
        return found

    def answer(self, intent, text, site):
        handler = getattr(self, f"_{intent}", None)
        return handler(text, site) if handler else self.fallback(site)

    def fallback(self, site):
        return ("Maaf, saya belum yakin memahami pertanyaannya. Untuk jawaban pasti, silakan chat admin di "
                f"WhatsApp {site.get('whatsapp', '')} ya.")

    # --- intent handlers ------------------------------------------------ #
    def _salam(self, text, site):
        return (f"Halo! Selamat datang di {site.get('nama_bengkel', 'Wira Custom LED')}. Saya bisa bantu cek harga "
                "lampu & skotlet, kasih rekomendasi sesuai kendaraan dan budget, info paket, lokasi, jam buka, "
                "dan cara booking. Mau tanya apa?")

    def _terima_kasih(self, text, site):
        return "Sama-sama! Kalau ada yang ingin ditanyakan lagi, langsung chat saja ya. Sampai jumpa di bengkel 🙌"

    def _harga(self, text, site):
        found = self._find(text)
        if found:
            return ("Berikut harga dari katalog kami yang paling sesuai:\n" + "\n".join(_item_line(x) for x in found)
                    + "\nHarga bisa menyesuaikan kondisi kendaraan; final dikonfirmasi saat pengecekan.")
        lines = [f"• {r.nama}: {rupiah(r.tarif_min)}–{rupiah(r.tarif_max)}" for r in self.services.head(6).itertuples()]
        return ("Produk yang dimaksud belum saya temukan. Ini contoh tarif jasa pasang kami:\n" + "\n".join(lines)
                + "\nSebutkan nama produk atau kendaraannya supaya saya bisa cek lebih tepat.")

    def _rekomendasi(self, text, site):
        kendaraan, budget = detect_vehicle(text), extract_budget(text)
        found = self.rec.recommend(text, kendaraan=kendaraan, budget=budget, k=3, min_score=0.05)
        if not found:
            return ("Ceritakan jenis kendaraan, masalah lampu/tampilan yang ingin diperbaiki, dan budget-nya. "
                    "Atau coba halaman Rekomendasi di menu untuk hasil yang lebih lengkap.")
        info = []
        if kendaraan:
            info.append(kendaraan.lower())
        if budget:
            info.append(f"budget {rupiah(budget)}")
        head = "Rekomendasi" + (f" untuk {', '.join(info)}" if info else "") + ":"
        if found[0]["over_budget"]:
            head = f"Belum ada yang pas di budget {rupiah(budget)}. Alternatif terdekat:"
        return (head + "\n" + "\n".join(_item_line(x) for x in found)
                + "\nUntuk pilihan lain, buka menu Rekomendasi di website.")

    def _stok(self, text, site):
        found = [x for x in self._find(text, k=2) if x["tipe"] == "Produk"]
        if not found:
            return f"Untuk cek ketersediaan barang, sebutkan nama produknya atau hubungi WhatsApp {site.get('whatsapp')}."
        lines = [f"• {x['nama']} — {rupiah(x['harga_barang'])}, stok awal tercatat {x['stok']} unit" for x in found]
        return ("Produk yang cocok di katalog kami:\n" + "\n".join(lines)
                + f"\nStok bisa berubah setiap hari, mohon konfirmasi ketersediaan terbaru via WhatsApp {site.get('whatsapp')}.")

    def _paket_promo(self, text, site):
        kendaraan = detect_vehicle(text)
        pk = self.packages
        if kendaraan:
            pk = pk[pk["kendaraan"].str.contains(kendaraan)]
        found = [x for x in self._find(text, k=5, min_score=0.08) if x["tipe"] == "Paket"]
        rows = found[:4] if found else pk.head(4).to_dict("records")
        lines = []
        for p in rows:
            nama, harga = p["nama"], p.get("harga_paket", p.get("total"))
            normal = p.get("harga_normal")
            hemat = f" (normal {rupiah(normal)})" if normal and normal > harga else ""
            lines.append(f"• {nama}: {rupiah(harga)}{hemat}")
        return ("Paket terima beres (barang + jasa pasang) yang tersedia:\n" + "\n".join(lines)
                + "\nLihat semua paket lewat menu Rekomendasi atau tanya admin untuk promo terbaru.")

    def _lokasi(self, text, site):
        return (f"{site.get('nama_bengkel', 'Wira Custom LED')} berlokasi di {site.get('alamat', '')}. "
                f"Petunjuk arah: {site.get('maps_url', '')}")

    def _jam_buka(self, text, site):
        return f"Jam operasional: {site.get('jam_buka', '')}. Info cepat via WhatsApp {site.get('whatsapp', '')}."

    def _booking(self, text, site):
        return ("Cara booking: 1) Masuk/daftar akun, 2) buka menu Layanan dan pilih jasa pemasangan, "
                "3) klik Booking lalu pilih kendaraan, tanggal, dan jam. Status booking bisa dipantau di dashboard. "
                f"Butuh slot mendesak? Hubungi WhatsApp {site.get('whatsapp', '')}.")

    def _durasi(self, text, site):
        found = self._find(text, k=3)
        if found:
            lines = [f"• {x['nama']}: ± {x['waktu']}" for x in found]
            return "Estimasi lama pengerjaan:\n" + "\n".join(lines) + "\nWaktu aktual mengikuti antrean dan kondisi kendaraan."
        lines = [f"• {r.nama}: {r.waktu}" for r in self.services.itertuples()][:6]
        return "Estimasi waktu jasa pasang kami:\n" + "\n".join(lines)

    def _garansi(self, text, site):
        found = [x for x in self._find(text, k=2) if "garansi" in str(x["detail"]).lower()]
        extra = "".join(f"\n• {x['nama']}: {x['detail']}" for x in found)
        return ("Ketentuan garansi dikonfirmasi per produk dan jasa sebelum pengerjaan." + extra
                + f"\nUntuk klaim, bawa kendaraan dan bukti transaksi, atau hubungi WhatsApp {site.get('whatsapp', '')}.")

    def _pembayaran(self, text, site):
        return ("Metode pembayaran (tunai/transfer/QRIS) dan ketentuan DP dikonfirmasi langsung oleh admin. "
                f"Silakan tanyakan via WhatsApp {site.get('whatsapp', '')}.")

    def _di_luar_layanan(self, text, site):
        return (f"Maaf, {site.get('nama_bengkel', 'Wira Custom LED')} khusus menangani lampu kendaraan "
                "(LED, projie/BiLED, foglamp, lampu tembak, DRL, kelistrikan lampu) serta skotlet & wrapping. "
                "Untuk servis mesin, ban, atau oli silakan ke bengkel umum. Ada yang bisa dibantu soal lampu atau skotlet?")

    def _keluhan(self, text, site):
        return ("Mohon maaf atas kendalanya 🙏 Supaya cepat ditangani, kirim foto/video masalah dan tanggal "
                f"pemasangan ke WhatsApp {site.get('whatsapp', '')}. Teknisi kami akan cek dan bantu solusinya.")
