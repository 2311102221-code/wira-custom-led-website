"""Pra-pemrosesan teks Bahasa Indonesia informal (chat pelanggan bengkel)."""
import re

# Singkatan/slang yang umum di chat WhatsApp pelanggan -> bentuk baku.
SLANG = {
    "brp": "berapa", "brapa": "berapa", "berapaan": "berapa", "hrg": "harga", "hrga": "harga",
    "gmn": "gimana", "gmna": "gimana", "bagaimana": "gimana", "gk": "gak", "ga": "gak", "nggak": "gak",
    "tdk": "tidak", "yg": "yang", "dgn": "dengan", "utk": "untuk", "buat": "untuk", "sy": "saya",
    "aku": "saya", "gw": "saya", "gue": "saya", "sm": "sama", "jg": "juga", "lg": "lagi", "dmn": "dimana",
    "mana": "mana", "tmpt": "tempat", "bs": "bisa", "bsa": "bisa", "sdh": "sudah", "udh": "sudah",
    "udah": "sudah", "blm": "belum", "msh": "masih", "trs": "terus", "krn": "karena", "jd": "jadi",
    "pasangin": "pasang", "masangin": "pasang", "dipasang": "pasang", "pemasangan": "pasang",
    "projie": "projektor", "proji": "projektor", "projector": "projektor", "projie,": "projektor",
    "biled": "biled", "bi-led": "biled", "lampunya": "lampu", "lampuny": "lampu", "skotlet": "skotlet",
    "scotlet": "skotlet", "sotlet": "skotlet", "stiker": "stiker", "sticker": "stiker", "wrap": "wrapping",
    "rb": "ribu", "k": "ribu", "jt": "juta", "thx": "terima kasih", "tq": "terima kasih", "makasih": "terima kasih",
    "mksh": "terima kasih", "trims": "terima kasih", "ok": "oke", "okey": "oke", "sip": "oke",
    "bkin": "bikin", "bikinin": "bikin", "dong": "", "deh": "", "sih": "", "nih": "", "kak": "", "kk": "",
    "min": "", "mimin": "", "gan": "", "bang": "", "bro": "", "mas": "", "mbak": "", "om": "", "ya": "",
    "yah": "", "aja": "saja", "ajah": "saja", "doang": "saja", "bgt": "banget", "byk": "banyak",
}
STOPWORDS = {"", "di", "ke", "dari", "yang", "dan", "atau", "itu", "ini", "untuk", "saya", "apa", "apakah",
             "ada", "mau", "ingin", "pengen", "tolong", "mohon", "bisa", "dengan", "sama", "juga", "saja",
             "kalau", "kalo", "klo", "nya", "lah", "kah", "pun", "punya", "jadi", "aku", "kami", "kita"}


def normalize(text):
    """Huruf kecil, buang tanda baca, ganti slang ke bentuk baku."""
    text = (text or "").lower()
    text = re.sub(r"(\d+)\s*(rb|k|ribu)\b", r"\1 ribu", text)
    text = re.sub(r"(\d+)\s*(jt|juta)\b", r"\1 juta", text)
    tokens = re.findall(r"[a-z0-9]+", text)
    out = []
    for tok in tokens:
        tok = re.sub(r"(.)\1{2,}", r"\1", tok)  # "haloooo" -> "halo"
        rep = SLANG.get(tok, tok)
        if rep:
            out.append(rep)
    return " ".join(out)


def content_tokens(text):
    return [t for t in normalize(text).split() if t not in STOPWORDS]


_NUM = r"(\d+(?:[.,]\d+)*)"


def extract_budget(text):
    """Ambil angka budget dari teks bebas: '500rb', '1,5 juta', 'Rp300.000', '300k'.
    Mengembalikan int rupiah atau None."""
    low = (text or "").lower()
    m = re.search(_NUM + r"\s*(jt|juta)\b", low)
    if m:
        return int(float(m.group(1).replace(".", "").replace(",", ".")) * 1_000_000)
    m = re.search(_NUM + r"\s*(rb|ribu|k)\b", low)
    if m:
        return int(float(m.group(1).replace(".", "").replace(",", ".")) * 1_000)
    m = re.search(r"rp\.?\s*" + _NUM, low)
    if m:
        return int(re.sub(r"[.,]", "", m.group(1)))
    m = re.search(r"\b(\d{5,8})\b", low)
    if m:
        return int(m.group(1))
    return None


MOTOR_WORDS = {"motor", "matic", "bebek", "beat", "vario", "nmax", "pcx", "aerox", "mio", "scoopy", "supra",
               "vixion", "cb150r", "ninja", "adv", "vespa", "genio", "fazzio", "filano", "satria", "klx", "moge",
               "xmax", "lexi", "revo", "jupiter", "cbr", "r15", "gsx"}
MOBIL_WORDS = {"mobil", "avanza", "xenia", "brio", "innova", "jazz", "agya", "ayla", "calya", "sigra", "ertiga",
               "pajero", "fortuner", "civic", "rush", "terios", "xpander", "livina", "hrv", "crv", "yaris",
               "alphard", "carry", "pickup", "truk", "l300", "apv", "mpv", "suv"}


SKOTLET_WORDS = {"skotlet", "scotlet", "stiker", "sticker", "decal", "wrap", "wrapping", "carbon", "kevlar", "lembayung",
                 "bunglon", "chameleon", "chrome", "doff", "glossy", "ppf", "laminating", "reflektif", "reflektor",
                 "smoke", "mika", "oracal", "vinyl", "cutting", "satin", "macaron", "metalik", "candy"}
LAMPU_WORDS = {"lampu", "led", "projie", "projector", "projektor", "biled", "bohlam", "headlamp", "foglamp", "drl", "alis",
               "sein", "senja", "devil", "angel", "eye", "relay", "flasher", "tembak", "worklight", "h4", "h6", "h7", "h11",
               "hid", "xenon", "stoplamp", "lumen"}


def detect_lini(text):
    """'Skotlet' bila menyebut bahan skotlet/stiker (termasuk skotlet lampu), 'Lampu' bila hanya
    menyebut lampu, selain itu None (cari di semua lini)."""
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    if tokens & SKOTLET_WORDS:
        return "Skotlet"
    if tokens & LAMPU_WORDS:
        return "Lampu"
    return None


def detect_vehicle(text):
    """'Motor', 'Mobil', atau None berdasarkan kata kunci/merek kendaraan di teks."""
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    motor, mobil = bool(tokens & MOTOR_WORDS), bool(tokens & MOBIL_WORDS)
    if motor and not mobil:
        return "Motor"
    if mobil and not motor:
        return "Mobil"
    return None
