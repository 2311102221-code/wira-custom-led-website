"""Pembangkit dataset SIMULASI untuk melatih & menguji model.

Dataset Excel dari bengkel berisi katalog (produk, jasa, paket) tetapi belum
memuat riwayat booking maupun log percakapan pelanggan. Agar pipeline ML bisa
dibangun dan dievaluasi, modul ini membuat:

1. ``chatbot_intents.csv``      - pertanyaan berlabel intent dari template + augmentasi (data latih).
2. ``chatbot_test_manual.csv``  - pertanyaan uji ditulis manual dengan gaya berbeda dari template.
3. ``rekomendasi_uji.csv``      - skenario kebutuhan pelanggan + item yang relevan (untuk Precision@K dsb).
4. ``booking_history.csv``      - riwayat booking harian 2024-01-01 s.d. 2026-11-29 dengan pola musiman.

SEMUA DATA DI ATAS ADALAH SIMULASI (seed tetap = bisa direproduksi). Ganti dengan
data riil bengkel begitu tersedia; pipeline training tidak perlu diubah.
"""
import os
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .catalog import BASE_DIR, load_services

GENERATED_DIR = os.path.join(BASE_DIR, "dataset", "generated")
SEED = 42

# --------------------------------------------------------------------------- #
# 1. Dataset intent chatbot
# --------------------------------------------------------------------------- #
PRODUK = ["projie", "projektor biled", "biled", "mini projie h4", "lampu led h6", "bohlam led", "lampu utama",
          "foglamp", "foglamp biled", "lampu tembak", "lampu tembak d2", "lampu alis", "drl", "devil eye",
          "lampu sein", "flasher", "relay set", "saklar stang", "lampu senja", "lampu stop", "skotlet",
          "skotlet lampu", "skotlet smoke", "skotlet carbon", "skotlet lembayung", "skotlet bunglon",
          "wrapping full body", "wrapping kap mesin", "stiker lis velg", "ppf anti gores", "retrofit",
          "aes turbo", "bullaes d3", "osram t19", "luximos", "vinyx q4x", "duomotor d2", "skotlet chrome"]
KENDARAAN = ["vario", "beat", "nmax", "pcx", "aerox", "mio", "scoopy", "supra", "vixion", "avanza", "xenia",
             "brio", "innova", "jazz", "agya", "motor matic", "motor bebek", "mobil", "motor", "ertiga"]
BUDGET = ["100rb", "200 ribu", "300k", "500rb", "1 juta", "1,5 juta", "250rb", "Rp400.000", "2 juta", "150k"]
MASALAH = ["lampu redup", "lampu kurang terang", "malam gak keliatan", "kena hujan gelap", "lampu kuning jelek",
           "pengen tampilan keren", "mau touring", "body baret", "cat kusam", "mika lampu buram"]

TEMPLATES = {
    "salam": [
        "halo", "hai", "halo kak", "hallo min", "permisi", "selamat pagi", "selamat siang", "selamat sore",
        "selamat malam", "assalamualaikum", "pagi min", "sore kak", "hai wira custom", "halo admin",
        "tes", "p", "halo bang", "met malam", "siang gan", "halo, ada orang?",
    ],
    "terima_kasih": [
        "terima kasih", "makasih kak", "makasih infonya", "oke makasih", "thx min", "siap terima kasih",
        "oke kak nanti saya kabari", "mantap terima kasih", "sip, makasih ya", "thank you", "tq gan",
        "oke noted", "baik kak terima kasih banyak", "infonya membantu, makasih",
    ],
    "harga": [
        "berapa harga {produk}", "harga {produk} berapa", "{produk} berapaan", "biaya pasang {produk} berapa",
        "brp harga {produk} untuk {kendaraan}", "kisaran harga {produk}", "pasang {produk} di {kendaraan} habis berapa",
        "harga {produk} plus pasang berapa", "berapa ongkos pasang {produk}", "{produk} harganya berapa ya",
        "list harga {produk}", "ada price list {produk}", "tarif jasa pasang {produk} berapa",
        "total biaya {produk} terima beres berapa", "harga jual {produk}", "{produk} {kendaraan} kena berapa",
        "minta harga {produk} dong", "budget buat {produk} kira kira berapa",
        "biaya ganti {produk} berapa", "ganti {produk} di {kendaraan} habis berapa", "ongkos ganti {produk}",
    ],
    "rekomendasi": [
        "rekomendasi lampu untuk {kendaraan}", "{masalah}, enaknya pasang apa", "{kendaraan} saya {masalah}, solusinya apa",
        "saran lampu buat {kendaraan} budget {budget}", "budget {budget} dapat apa untuk {kendaraan}",
        "lampu yang cocok untuk {kendaraan} apa", "bagusnya pasang apa di {kendaraan}", "{masalah} gimana solusinya",
        "mau upgrade lampu {kendaraan} tapi bingung", "yang paling terang untuk {kendaraan} apa",
        "skotlet yang bagus untuk {kendaraan} apa", "mau {kendaraan} keliatan keren, saran dong",
        "pilihan terbaik dengan budget {budget}", "lebih bagus {produk} atau biled", "rekomendasi paket untuk {kendaraan}",
        "cocoknya {produk} atau yang lain untuk {kendaraan}", "{kendaraan} enaknya dipasang apa biar terang",
    ],
    "lokasi": [
        "lokasi bengkel dimana", "alamatnya dimana", "bengkelnya di mana", "share lokasi dong",
        "minta alamat lengkap", "lokasi wira custom dimana", "tempatnya sebelah mana", "ada google maps nya",
        "patokan lokasinya apa", "jauh gak dari purwokerto", "di sokaraja sebelah mana", "alamat workshop dimana",
        "posisi bengkel dimana", "kalau mau datang ke mana",
    ],
    "jam_buka": [
        "jam buka kapan", "buka jam berapa", "tutup jam berapa", "hari minggu buka", "hari ini buka gak",
        "jam operasional bengkel", "sabtu buka sampai jam berapa", "malam masih buka", "besok buka",
        "libur hari apa", "lebaran buka gak", "jam kerja bengkel", "bukanya dari jam berapa", "sekarang masih buka",
    ],
    "booking": [
        "cara booking gimana", "mau booking pasang {produk}", "bisa booking untuk besok", "daftar antrian gimana",
        "mau pesan jadwal pasang", "bisa reservasi dulu", "booking lewat mana", "jadwal kosong kapan",
        "saya mau datang hari sabtu bisa", "harus booking dulu atau langsung datang", "cara pesan jasa pasang",
        "mau antri pasang {produk} di {kendaraan}", "slot hari ini masih ada", "bisa ambil jadwal minggu depan",
        "booking {produk} untuk {kendaraan} gimana caranya",
    ],
    "durasi": [
        "pasang {produk} berapa lama", "lama pengerjaan {produk}", "berapa jam pengerjaannya", "bisa ditunggu gak",
        "{produk} selesai berapa jam", "estimasi waktu pasang {produk}", "kalau wrapping full body lama gak",
        "sehari jadi gak", "bisa ditinggal dulu motornya", "proses pasang {produk} lama ga",
        "kira kira selesai jam berapa kalau datang pagi", "retrofit butuh waktu berapa hari",
    ],
    "garansi": [
        "ada garansi", "garansinya berapa lama", "kalau rusak bisa klaim", "{produk} bergaransi gak",
        "garansi pemasangan ada", "kalau lampu mati bisa diganti", "garansi toko berapa bulan",
        "jaminan kalau mika berembun", "{produk} ada garansi resmi", "kalau skotlet ngelupas garansi gak",
        "klaim garansi gimana caranya", "garansinya pemasangan atau barang",
    ],
    "stok": [
        "{produk} ready", "{produk} ready stok", "stok {produk} masih ada", "{produk} ada barangnya",
        "barangnya ready gak", "{produk} tersedia gak", "ada stok {produk} untuk {kendaraan}",
        "masih ada {produk}", "{produk} kosong ya", "kapan restock {produk}", "{produk} warna lain ada",
        "jual {produk} gak", "ada jual {produk} saja tanpa pasang",
    ],
    "paket_promo": [
        "ada promo", "ada paket hemat", "promo bulan ini apa", "paket bundling apa saja", "ada diskon",
        "paket terima beres ada", "paket {produk} ada", "ada paket untuk {kendaraan}", "paket touring ada gak",
        "promo pasang {produk}", "paket full body {kendaraan} berapa", "ada potongan harga",
        "paket hemat motor matic", "promo akhir tahun ada",
    ],
    "pembayaran": [
        "bisa bayar transfer", "bayarnya pakai apa", "bisa qris", "bisa dp dulu", "bisa cicil",
        "pembayaran bisa cash", "bisa bayar pakai ewallet", "harus dp berapa", "bayar setelah selesai bisa",
        "bisa pakai kartu debit", "metode pembayaran apa saja", "transfer ke rekening mana",
    ],
    "keluhan": [
        "lampu yang kemarin dipasang mati", "{produk} saya kedip kedip", "mika lampu jadi berembun",
        "skotlet saya ngelupas", "kok lampunya jadi redup lagi", "hasil pasang kurang rapi", "aki saya jadi tekor",
        "lampu sein jadi cepat kedipnya", "{produk} yang dibeli rusak", "kecewa sama hasilnya",
        "lampu mati sebelah setelah dipasang", "kabelnya panas", "skotlet menggelembung",
    ],
    # Pertanyaan di luar layanan bengkel lampu & skotlet -> diarahkan dengan sopan.
    "di_luar_layanan": [
        "bisa ganti oli", "servis mesin {kendaraan} bisa", "tambal ban bisa", "bisa cuci motor",
        "ganti kampas rem bisa gak", "bisa cat ulang body {kendaraan}", "terima tune up", "bisa ganti aki",
        "jual sparepart mesin", "bisa perbaiki ac mobil", "turun mesin bisa", "jual helm gak",
        "bisa ganti ban {kendaraan}", "servis cvt bisa", "jual motor bekas", "bisa spooring balancing",
        "pasang kaca film mobil bisa", "bisa las knalpot", "ganti busi bisa", "terima servis injeksi",
    ],
}

PREFIX = ["", "", "", "kak ", "min ", "gan ", "permisi, ", "mau tanya ", "halo kak, ", "maaf mau tanya "]
SUFFIX = ["", "", "", " kak", " min", " ya", " gan", "?", " dong", "??", " bang"]
SLANGIFY = {"berapa": ["brp", "brapa", "berapa"], "harga": ["hrg", "harga"], "gimana": ["gmn", "gimana"],
            "untuk": ["buat", "utk", "untuk"], "tidak": ["gak", "ga", "tdk"], "sudah": ["udah", "sdh"],
            "yang": ["yg", "yang"], "dimana": ["dmn", "dimana"], "terima kasih": ["makasih", "trims", "terima kasih"]}


def _typo(word, rng):
    if len(word) < 5 or rng.random() > 0.08:
        return word
    i = rng.randrange(1, len(word) - 1)
    return word[:i] + word[i + 1:] if rng.random() < 0.5 else word[:i] + word[i + 1] + word[i] + word[i + 2:]


def _augment(text, rng):
    for baku, variants in SLANGIFY.items():
        if baku in text and rng.random() < 0.5:
            text = text.replace(baku, rng.choice(variants))
    text = " ".join(_typo(w, rng) for w in text.split())
    text = rng.choice(PREFIX) + text + rng.choice(SUFFIX)
    return text.upper() if rng.random() < 0.03 else text


def generate_intent_dataset(per_template=6, seed=SEED):
    rng = random.Random(seed)
    rows = []
    for intent, templates in TEMPLATES.items():
        for tid, tpl in enumerate(templates):
            reps = per_template if "{" in tpl else max(2, per_template // 2)
            seen = set()
            for _ in range(reps * 3):
                if len(seen) >= reps:
                    break
                text = tpl.format(produk=rng.choice(PRODUK), kendaraan=rng.choice(KENDARAAN),
                                  budget=rng.choice(BUDGET), masalah=rng.choice(MASALAH))
                text = _augment(text, rng)
                if text not in seen:
                    seen.add(text)
                    rows.append({"text": text, "intent": intent, "template_id": f"{intent}-{tid}"})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# Pertanyaan uji: ditulis manual dengan gaya/kosakata yang sengaja berbeda dari
# template latih, untuk mengukur kemampuan generalisasi (bukan hafalan template).
MANUAL_TEST = [
    ("selamat sore wira custom", "salam"), ("hai kak mau nanya nih", "salam"), ("assalamualaikum admin", "salam"),
    ("halo selamat siang", "salam"), ("pagiii", "salam"),
    ("siap kak, makasih banyak ya infonya", "terima_kasih"), ("oke deh thanks", "terima_kasih"),
    ("baik, terimakasih atas jawabannya", "terima_kasih"), ("mantap, nuhun kak", "terima_kasih"),
    ("kalau projie AES 2.5 inch harganya brp ya", "harga"), ("skotlet carbon buat spakbor kena berapa?", "harga"),
    ("full wrapping mobil avanza harganya kisaran berapa", "harga"), ("lampu tembak d2 berapaan sekarang", "harga"),
    ("biaya ganti bohlam led motor beat", "harga"), ("ongkos pasang foglamp mobil brp min", "harga"),
    ("harga lampu senja t10 satuan", "harga"), ("devil eye harganya berapa sepasang", "harga"),
    ("motor vario saya lampunya redup banget kalo malem, enaknya diapain ya", "rekomendasi"),
    ("punya duit 300rb pengen lampu motor lebih terang, cocoknya apa", "rekomendasi"),
    ("mobil brio sering lewat jalan gelap pas hujan, saran lampu dong", "rekomendasi"),
    ("nmax pengen dibikin keren tampilannya, bagusnya skotlet apa", "rekomendasi"),
    ("buat touring jauh lampu apa yang mantap", "rekomendasi"), ("mending biled atau mini projie buat beat?", "rekomendasi"),
    ("rekomen lampu utama paling terang buat innova", "rekomendasi"),
    ("ada saran upgrade lampu buat motor bebek lama", "rekomendasi"),
    ("bengkel wira custom itu di jalan apa ya", "lokasi"), ("minta share loc kak", "lokasi"),
    ("dari terminal purwokerto ke bengkel lewat mana", "lokasi"), ("alamat lengkapnya tolong dikirim", "lokasi"),
    ("tempatnya deket pasar sokaraja bukan", "lokasi"),
    ("hari minggu tetap buka kak?", "jam_buka"), ("kalau jam 8 malam masih bisa datang", "jam_buka"),
    ("bukanya mulai jam brp", "jam_buka"), ("tanggal merah buka gak", "jam_buka"), ("operasional sampe jam berapa", "jam_buka"),
    ("mau ambil antrian pasang projie hari sabtu", "booking"), ("gimana caranya pesan jadwal lewat web", "booking"),
    ("besok pagi ada slot kosong buat pasang lampu?", "booking"), ("perlu janjian dulu gak sebelum ke bengkel", "booking"),
    ("saya mau reservasi wrapping nmax minggu depan", "booking"),
    ("retrofit biled mobil kelar berapa jam", "durasi"), ("ganti bohlam doang lama gak kak", "durasi"),
    ("full body motor bisa selesai sehari?", "durasi"), ("kalau ditungguin kira kira berapa lama", "durasi"),
    ("pengerjaan wrapping atap mobil makan waktu berapa", "durasi"),
    ("lampunya ada garansinya gak", "garansi"), ("kalau ada masalah setelah dipasang bisa balik lagi?", "garansi"),
    ("luximos katanya garansi setahun, bener?", "garansi"), ("garansi jasa pasangnya berapa hari", "garansi"),
    ("kalau berembun setelah buka mika ditanggung?", "garansi"),
    ("osram t19 masih ada barang?", "stok"), ("foglamp vinyx q5 ready gak kak", "stok"),
    ("skotlet lembayung warna pink ada?", "stok"), ("relay set biled lagi kosong ya", "stok"),
    ("bisa beli barangnya aja tanpa dipasang?", "stok"),
    ("ada paket hemat buat motor matic gak", "paket_promo"), ("lagi ada diskon apa bulan ini", "paket_promo"),
    ("paket foglamp mobil isinya apa aja", "paket_promo"), ("ada bundling lampu + pasang?", "paket_promo"),
    ("promo full body nmax berapa", "paket_promo"),
    ("bisa bayar pake qris gak", "pembayaran"), ("boleh dp dulu kak?", "pembayaran"),
    ("pembayarannya bisa via transfer bank", "pembayaran"), ("bisa pakai gopay atau ovo", "pembayaran"),
    ("lunas di akhir boleh?", "pembayaran"),
    ("lampu yang dipasang minggu lalu sekarang mati sebelah", "keluhan"),
    ("kok skotletnya udah ngelupas padahal baru seminggu", "keluhan"),
    ("setelah pasang biled aki jadi soak", "keluhan"), ("mika saya jadi berembun dalamnya", "keluhan"),
    ("lampu tembak kedap kedip sendiri", "keluhan"),
    ("apakah bisa ganti oli sekalian", "di_luar_layanan"), ("bengkel ini bisa servis rutin motor?", "di_luar_layanan"),
    ("ban bocor bisa ditambal disana", "di_luar_layanan"), ("mau cat ulang velg bisa?", "di_luar_layanan"),
    ("terima perbaikan mesin mobil gak", "di_luar_layanan"),
]


# --------------------------------------------------------------------------- #
# 2. Skenario uji sistem rekomendasi
# --------------------------------------------------------------------------- #
# Setiap skenario: kebutuhan pelanggan + kode item yang dianggap relevan oleh
# penilai (developer, berdasar katalog). Item relevan dipilih tanpa melihat
# hasil model untuk menghindari bias.
REKOMENDASI_UJI = [
    ("lampu utama motor redup pengen lebih terang", "Motor", 300000,
     "SKU-MNB-002 SKU-LED-001 SKU-LED-002 SKU-LED-003 SKU-MNB-001 SKU-MNB-003 SKU-MNB-004 SKU-MNB-005 SKU-MNB-006 PKT-001 PKT-002"),
    ("mau pasang biled projector supaya cahaya fokus dan cut off rapi", "Motor", 1500000,
     "SKU-BLD-001 SKU-BLD-002 PKT-006 SKU-MNB-004 SKU-MNB-005 SKU-MNB-006 SKU-MNB-001"),
    ("mobil sering lewat jalan gelap saat hujan dan kabut", "Mobil", 1500000,
     "SKU-FGL-001 SKU-FGL-002 PKT-008"),
    ("lampu tembak buat touring malam", "Motor", 500000,
     "SKU-MDL-001 SKU-MDL-002 SKU-MDL-003 SKU-SRT-001 PKT-003 PKT-004"),
    ("pengen lampu alis drl running biar motor keliatan ganteng", "Motor", 300000,
     "SKU-DRL-001 SKU-DRL-002 SKU-DRL-003 SKU-DRL-004 SKU-DME-001 PKT-005"),
    ("lampu sein motor kedipnya kecepetan setelah ganti led", "Motor", 100000,
     "SKU-FLS-001 SKU-SEI-001"),
    ("lampu senja dan plat nomor mau diganti led", "Mobil", 100000,
     "SKU-SNJ-001 SKU-SNJ-002"),
    ("lampu rem belakang mau yang kedip running", "Motor", 100000,
     "SKU-STP-001"),
    ("motor lama arus ac mau pasang lampu besar butuh relay", "Motor", 200000,
     "SKU-KBL-001 SKU-KBL-002 SKU-KBL-003 SKU-SKL-001"),
    ("lampu headlamp mobil h4 plug and play lebih terang", "Mobil", 400000,
     "SKU-MNB-001 SKU-MNB-003 SKU-MNB-004 SKU-MNB-005 SKU-MNB-006 PKT-007"),
    ("retrofit sepasang biled untuk mobil", "Mobil", 3000000,
     "SKU-BLD-001 SKU-BLD-002 PKT-009"),
    ("mika lampu depan mau dibikin smoke gelap", "Motor", 100000,
     "SKT-LMP-001 SKT-LMP-003 PKT-SKT-01"),
    ("skotlet lampu bunglon pelangi buat headlamp", "Motor", 100000,
     "SKT-LMP-003 SKT-LMP-001 PKT-SKT-01"),
    ("speedometer baret mau dilapisi anti gores", "Motor", 100000,
     "SKT-LMP-005 SKT-LMP-002 SKT-PPF-001"),
    ("spakbor dan knalpot mau dilapisi carbon", "Motor", 150000,
     "SKT-CRB-001 SKT-CRB-002 SKT-CRB-003 PKT-SKT-02"),
    ("full body beat warna hitam doff", "Motor", 250000,
     "SKT-PLS-002 SKT-PLS-001 PKT-SKT-03"),
    ("ganti warna body vario jadi nardo grey glossy", "Motor", 400000,
     "SKT-PLS-006 SKT-PLS-005 SKT-PLS-003 PKT-SKT-04"),
    ("nmax mau warna lembayung yang berubah kena matahari", "Motor", 600000,
     "SKT-LMB-001 SKT-LMB-002 SKT-LMB-003 SKT-LMB-004 PKT-SKT-05"),
    ("vespa mau warna pastel mint lilac", "Motor", 500000,
     "SKT-LMB-003 SKT-LMB-001 PKT-SKT-05"),
    ("atap mobil mau dibuat hitam glossy panoramic", "Mobil", 800000,
     "SKT-PLS-007 SKT-CRM-004 PKT-SKT-06"),
    ("kap mesin mobil mau carbon kevlar", "Mobil", 600000,
     "SKT-CRB-004 PKT-SKT-07"),
    ("cat mobil baru mau dilindungi dari baret", "Mobil", 800000,
     "SKT-PPF-002"),
    ("motor baru cat body mau dilaminating bening anti gores", "Motor", 200000,
     "SKT-PPF-001"),
    ("lis velg reflektif menyala", "Motor", 100000,
     "SKT-RFL-002 SKT-RFL-001"),
    ("stiker reflektor uji kir truk box", "Mobil", 100000,
     "SKT-RFL-003 SKT-RFL-001"),
    ("full wrapping mobil ganti warna satin", "Mobil", 4000000,
     "SKT-CRM-004 SKT-CRM-003"),
    ("lis body motor mau chrome emas", "Motor", 150000,
     "SKT-CRM-002"),
    ("budget minim ganti bohlam motor matic led", "Motor", 60000,
     "SKU-LED-002 PKT-001 SKU-LED-001"),
    ("lampu kabin mobil gelap", "Mobil", 50000,
     "SKU-SNJ-001 SKU-SNJ-002"),
    ("lampu sorot offroad tambahan", "Mobil", 400000,
     "SKU-SRT-001 SKU-MDL-001 SKU-MDL-002 SKU-MDL-003"),
]


# --------------------------------------------------------------------------- #
# 3. Riwayat booking harian
# --------------------------------------------------------------------------- #
LEBARAN = [date(2024, 4, 10), date(2025, 3, 31), date(2026, 3, 20), date(2027, 3, 10)]
HISTORY_START = date(2024, 1, 1)   # Senin
HISTORY_END = date(2026, 11, 29)   # Minggu terakhir sebelum hari ini (2026-12-02)

# Bobot permintaan per jasa (perkiraan: jasa murah/cepat lebih sering).
SERVICE_WEIGHT = {
    "SRV-001": 22, "SRV-002": 14, "SRV-003": 7, "SRV-004": 3, "SRV-005": 6, "SRV-006": 2, "SRV-007": 3,
    "SRV-008": 4, "SRV-009": 2, "SRV-010": 6, "SRV-SKT-01": 10, "SRV-SKT-02": 7, "SRV-SKT-03": 5,
    "SRV-SKT-04": 4, "SRV-SKT-05": 3, "SRV-SKT-06": 2, "SRV-SKT-07": 1,
}
RAINY_BOOST = {"SRV-003": 1.6, "SRV-004": 1.8, "SRV-007": 2.0, "SRV-002": 1.2}
MUDIK_BOOST = {"SRV-001": 1.3, "SRV-002": 1.4, "SRV-008": 1.5, "SRV-009": 1.5, "SRV-010": 1.2}
WEEKDAY_MULT = [0.80, 0.78, 0.85, 0.90, 0.95, 1.45, 1.30]


def lebaran_phase(d):
    """'mudik' (21 hari sebelum Lebaran), 'libur' (H-1 s.d. H+5), atau None."""
    for leb in LEBARAN:
        delta = (d - leb).days
        if -21 <= delta < -1:
            return "mudik"
        if -1 <= delta <= 5:
            return "libur"
    return None


def daily_rate(d):
    years = (d - HISTORY_START).days / 365.25
    rate = 3.2 * (1 + 0.22 * years)                     # tren pertumbuhan usaha
    rate *= WEEKDAY_MULT[d.weekday()]                  # akhir pekan lebih ramai
    if d.day >= 25 or d.day <= 3:
        rate *= 1.18                                   # efek gajian
    phase = lebaran_phase(d)
    if phase == "mudik":
        rate *= 1.65                                   # persiapan mudik
    elif phase == "libur":
        rate *= 0.25                                   # libur Lebaran
    if d.month == 12 and d.day >= 15:
        rate *= 1.25                                   # libur akhir tahun
    if d.month in (11, 12, 1, 2):
        rate *= 1.06                                   # musim hujan
    return rate


def generate_booking_history(start=HISTORY_START, end=HISTORY_END, seed=SEED):
    rng = np.random.default_rng(seed)
    services = load_services().set_index("kode")
    codes = list(SERVICE_WEIGHT)
    rows = []
    d = start
    while d <= end:
        lam = daily_rate(d) * rng.gamma(8, 1 / 8)      # overdispersi (lebih acak dari Poisson murni)
        n = rng.poisson(lam)
        if n:
            rainy = d.month in (11, 12, 1, 2)
            mudik = lebaran_phase(d) == "mudik"
            w = np.array([SERVICE_WEIGHT[c] * (RAINY_BOOST.get(c, 1) if rainy else 1)
                          * (MUDIK_BOOST.get(c, 1) if mudik else 1) for c in codes], dtype=float)
            picks = rng.choice(codes, size=n, p=w / w.sum())
            for code in picks:
                kend = services.loc[code, "kendaraan"]
                if kend == "Motor & Mobil":
                    kend = "Motor" if rng.random() < 0.72 else "Mobil"
                rows.append({"tanggal": d.isoformat(), "kode_jasa": code, "lini": services.loc[code, "lini"],
                             "kendaraan": kend, "nilai_jasa": int(services.loc[code, "tarif_standar"])})
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def write_all(out_dir=GENERATED_DIR):
    os.makedirs(out_dir, exist_ok=True)
    generate_intent_dataset().to_csv(os.path.join(out_dir, "chatbot_intents.csv"), index=False)
    pd.DataFrame(MANUAL_TEST, columns=["text", "intent"]).to_csv(
        os.path.join(out_dir, "chatbot_test_manual.csv"), index=False)
    pd.DataFrame(REKOMENDASI_UJI, columns=["kebutuhan", "kendaraan", "budget", "relevan"]).to_csv(
        os.path.join(out_dir, "rekomendasi_uji.csv"), index=False)
    generate_booking_history().to_csv(os.path.join(out_dir, "booking_history.csv"), index=False)
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write("PERHATIAN: file di folder ini adalah DATA SIMULASI yang dibangkitkan oleh ml/synthetic.py\n"
                 "(seed=42). Bukan data riil pelanggan/booking Wira Custom.\n"
                 "Ganti dengan data riil bila sudah tersedia (format kolom sama), lalu jalankan:\n"
                 "    python -m ml.train\n")
    return out_dir


if __name__ == "__main__":
    print("Dataset simulasi ditulis ke", write_all())
