"""Sistem rekomendasi content-based untuk katalog Wira Custom.

Alur:
1. Teks tiap item (nama + kategori + spesifikasi + peruntukan) diubah jadi vektor TF-IDF
   - level kata (unigram+bigram) -> menangkap istilah ("lampu tembak", "foglamp").
   - level karakter (3-5 gram)   -> tahan salah ketik & variasi ("projie"/"projektor").
2. Kebutuhan pelanggan dinormalisasi, lalu diperluas dengan kamus sinonim domain
   (bahasa pelanggan -> istilah katalog, mis. "hujan" -> "foglamp").
3. Skor = cosine similarity gabungan, setelah item disaring berdasar jenis
   kendaraan dan budget (harga terima beres = barang + jasa pasang).
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .text import normalize

# Kamus perluasan kueri: kata yang dipakai pelanggan -> istilah di katalog.
SYNONYMS = {
    "terang": "led projektor biled headlamp lampu utama", "redup": "led projektor biled headlamp lampu utama",
    "silau": "projektor biled cut off", "fokus": "projektor biled cut off lensa", "malam": "headlamp lampu utama led",
    "hujan": "foglamp kuning ip67 waterproof", "kabut": "foglamp kuning", "touring": "lampu tembak touring",
    "offroad": "worklight sorot offroad lampu tembak", "sorot": "lampu tembak worklight sorot",
    "keren": "alis drl devil eye variasi", "ganteng": "alis drl devil eye variasi", "gaya": "variasi drl alis",
    "tampilan": "variasi drl alis", "sein": "sein flasher", "kedip": "flasher sein", "kedipnya": "flasher sein",
    "rem": "stop", "plat": "senja t10", "kabin": "senja t10 kabin", "baret": "anti gores ppf laminating",
    "gores": "anti gores ppf laminating", "lindungi": "ppf proteksi", "dilindungi": "ppf proteksi anti baret",
    "warna": "skotlet body warna", "cat": "skotlet body", "body": "skotlet body wrapping", "smoke": "skotlet smoke mika",
    "mika": "skotlet lampu mika", "arus": "relay kabel", "ac": "relay ubah arus", "aki": "relay sekring",
    "matahari": "lembayung bunglon", "berubah": "lembayung bunglon chameleon", "pastel": "macaron mutiara",
    "mint": "macaron mint", "reflektif": "reflektif menyala", "velg": "lis velg reflektif", "kir": "reflektor kir truk",
    "emas": "chrome gold", "atap": "atap roof 152cm", "kap": "kap mesin 152cm", "kevlar": "forged carbon kevlar",
    "bohlam": "led bohlam utama", "lampu": "headlamp lampu utama", "hemat": "hemat murah", "murah": "hemat", "biled": "biled projektor",
}


# Jenis kendaraan sudah ditangani oleh filter, jadi kata generik ini dibuang dari
# teks agar tidak mendominasi kemiripan. Nama model (beat, nmax, avanza) tetap dipakai.
GENERIC = {"motor", "mobil", "kendaraan", "saya", "mau", "pengen", "kalau", "biar", "supaya", "lebih", "yang",
           # kata tanya harga: bukan ciri barang
           "harga", "harganya", "berapa", "berapaan", "brp", "biaya", "biayanya", "tarif", "price", "kisaran", "ya", "kak", "min"}


def clean(text):
    return " ".join(t for t in normalize(text).split() if t not in GENERIC)


def expand_query(text):
    norm = clean(text)
    extra = [SYNONYMS[t] for t in norm.split() if t in SYNONYMS]
    return norm + (" " + " ".join(extra) if extra else "")


class Recommender:
    def __init__(self, items, use_expansion=True, use_char=True, word_weight=0.6):
        self.items = items.reset_index(drop=True)
        self.use_expansion = use_expansion
        self.use_char = use_char
        self.word_weight = word_weight if use_char else 1.0
        docs = [clean(t) for t in self.items["teks"]]
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.word_mat = self.word_vec.fit_transform(docs)
        if use_char:
            self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.char_mat = self.char_vec.fit_transform(docs)

    # ------------------------------------------------------------------ #
    def scores(self, query):
        q = expand_query(query) if self.use_expansion else clean(query)
        s = cosine_similarity(self.word_vec.transform([q]), self.word_mat).ravel() * self.word_weight
        if self.use_char:
            s += cosine_similarity(self.char_vec.transform([q]), self.char_mat).ravel() * (1 - self.word_weight)
        return s

    def _mask(self, kendaraan=None, budget=None, lini=None):
        m = np.ones(len(self.items), dtype=bool)
        if lini in ("Lampu", "Skotlet"):
            m &= (self.items["lini"] == lini).to_numpy()
        if kendaraan == "Motor":
            m &= self.items["motor"].to_numpy()
        elif kendaraan == "Mobil":
            m &= self.items["mobil"].to_numpy()
        if budget:
            m &= (self.items["total"] <= budget).to_numpy()
        return m

    def rank(self, query, kendaraan=None, budget=None, lini=None):
        """Indeks item terurut skor tertinggi setelah filter. Untuk evaluasi."""
        s = self.scores(query)
        idx = np.where(self._mask(kendaraan, budget, lini))[0]
        return idx[np.argsort(-s[idx], kind="stable")], s

    def matched_terms(self, query, i, limit=4):
        q_terms = set(expand_query(query).split())
        item_terms = set(clean(self.items.at[i, "teks"]).split())
        return [t for t in q_terms & item_terms if len(t) > 2][:limit]

    def recommend(self, query, kendaraan=None, budget=None, k=5, min_score=0.02, lini=None):
        """Rekomendasi top-k. Bila tidak ada item dalam budget, kembalikan alternatif
        relevan terdekat di atas budget (ditandai ``over_budget``)."""
        order, s = self.rank(query, kendaraan, budget, lini)
        order = [i for i in order if s[i] >= min_score][:k]
        over = False
        if not order and budget:
            alt, s = self.rank(query, kendaraan, None, lini)
            alt = [i for i in alt if s[i] >= min_score][:20]
            order = sorted(alt, key=lambda i: (self.items.at[i, "total"] - budget, -s[i]))[:min(k, 3)]
            over = True
        out = []
        for i in order:
            row = self.items.iloc[i].to_dict()
            terms = self.matched_terms(query, i)
            row.update(score=float(s[i]), over_budget=over, matched=terms,
                       alasan=("Cocok dengan kata kunci: " + ", ".join(terms)) if terms
                       else "Kemiripan deskripsi dengan kebutuhanmu.")
            out.append(row)
        return out


# ---------------------------------------------------------------------- #
# Evaluasi
# ---------------------------------------------------------------------- #
def _metrics_for(ranked_codes, relevant, k):
    top = ranked_codes[:k]
    hits = [1 if c in relevant else 0 for c in top]
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    rr = next((1 / (i + 1) for i, c in enumerate(ranked_codes) if c in relevant), 0.0)
    return {
        "precision": sum(hits) / k,
        "recall": sum(hits) / len(relevant) if relevant else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
        "hit_rate": 1.0 if any(hits) else 0.0,
        "mrr": rr,
    }


def evaluate(rec, uji, k=5):
    """Precision@K, Recall@K, NDCG@K, HitRate@K, MRR rata-rata pada skenario uji.

    Item relevan yang tidak lolos filter kendaraan/budget tetap dihitung di recall,
    sehingga metrik juga mencerminkan efek filter."""
    rows = []
    for r in uji.itertuples():
        relevant = set(r.relevan.split())
        order, _ = rec.rank(r.kebutuhan, r.kendaraan, r.budget)
        codes = list(rec.items.loc[order, "kode"])
        rows.append(_metrics_for(codes, relevant, k))
    df = pd.DataFrame(rows)
    return {m: round(float(df[m].mean()), 4) for m in df.columns}


def evaluate_random_baseline(items, uji, k=5, repeats=30, seed=0):
    """Baseline: urutan acak setelah filter kendaraan & budget (tanpa ML)."""
    rng = np.random.default_rng(seed)
    rec = Recommender(items, use_expansion=False, use_char=False)
    rows = []
    for _ in range(repeats):
        for r in uji.itertuples():
            idx = np.where(rec._mask(r.kendaraan, r.budget))[0]
            rng.shuffle(idx)
            rows.append(_metrics_for(list(items.loc[idx, "kode"]), set(r.relevan.split()), k))
    df = pd.DataFrame(rows)
    return {m: round(float(df[m].mean()), 4) for m in df.columns}
