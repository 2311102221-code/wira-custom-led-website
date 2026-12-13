from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, g
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
from datetime import datetime, date, timedelta
import sqlite3, os, re, json, uuid, secrets, hmac, time, urllib.request, urllib.error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ml.service import get_ml
from ml.catalog import load_services as load_catalog_services, load_products as load_catalog_products, load_packages as load_catalog_packages
from ml.chatbot import INTENT_LABELS

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

DEFAULT_DEV_SECRET="ganti-secret-key-untuk-produksi"
app=Flask(__name__)
app.secret_key=os.environ.get("SECRET_KEY") or DEFAULT_DEV_SECRET
if app.secret_key==DEFAULT_DEV_SECRET:
    app.logger.warning("SECRET_KEY belum diatur di environment; ganti sebelum deploy ke produksi.")
app.config["MAX_CONTENT_LENGTH"]=5*1024*1024
app.config["SESSION_COOKIE_HTTPONLY"]=True
app.config["SESSION_COOKIE_SAMESITE"]="Lax"
# Di server (di belakang Nginx/Passenger dengan HTTPS): set BEHIND_PROXY=1 dan HTTPS=1 di .env
if os.environ.get("BEHIND_PROXY")=="1":
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app=ProxyFix(app.wsgi_app,x_for=1,x_proto=1,x_host=1)
if os.environ.get("HTTPS")=="1":
    app.config["SESSION_COOKIE_SECURE"]=True
app.config["PERMANENT_SESSION_LIFETIME"]=timedelta(hours=8)
BASE_DIR=os.path.dirname(__file__)
DB=os.path.join(BASE_DIR,"wira.db")
UPLOAD_ROOT=os.path.join(BASE_DIR,"static","uploads")
ALLOWED_IMAGE_EXTS={".png",".jpg",".jpeg",".webp"}
GALLERY_STAGES=["Sebelum Pengerjaan","Proses Pengerjaan","Sesudah Pengerjaan"]
BOOKING_BUSY_THRESHOLD=5
BOOKING_SLOTS=["09:00","10:00","11:00","13:00","14:00","15:00","16:00"]
DEFAULT_SETTINGS={
    "nama_bengkel":"Wira Custom LED",
    "kota":"Wiradadi, Sokaraja",
    "alamat":"Jl. Menteri Supeno, Dusun I Wiradadi, Kecamatan Sokaraja, Kabupaten Banyumas 53181",
    "whatsapp":"0812-1522-1829",
    "jam_buka":"Konfirmasi langsung melalui WhatsApp sebelum berkunjung",
    "maps_url":"https://www.google.com/maps/search/?api=1&query=Wira+Custom+LED%2C+Jl.+Menteri+Supeno%2C+Dusun+I+Wiradadi%2C+Sokaraja%2C+Banyumas+53181",
    "ambang_booking_padat":str(BOOKING_BUSY_THRESHOLD),
}

def normalize_wa_number(raw):
    """Normalize an Indonesian phone/WhatsApp number to wa.me international digits."""
    digits=re.sub(r"\D","",raw or "")
    if not digits:
        return "6281215221829"
    if digits.startswith("0"):
        return "62"+digits[1:]
    if digits.startswith("62"):
        return digits
    return "62"+digits

def get_settings(c=None):
    """Load workshop settings from SQLite with safe defaults and computed fields."""
    own_conn=c is None
    if own_conn:
        c=db()
    data=dict(DEFAULT_SETTINGS)
    try:
        for row in c.execute("SELECT key,value FROM settings").fetchall():
            if row["value"] is not None and str(row["value"]).strip()!="":
                data[row["key"]]=row["value"]
    finally:
        if own_conn:
            c.close()
    data["whatsapp_wa"]=normalize_wa_number(data.get("whatsapp"))
    try:
        threshold=int(data.get("ambang_booking_padat",BOOKING_BUSY_THRESHOLD))
        data["ambang_booking_padat_int"]=max(1,threshold)
    except (ValueError,TypeError):
        data["ambang_booking_padat_int"]=BOOKING_BUSY_THRESHOLD
    return data

def get_settings_cached():
    """Return workshop settings cached for the duration of the current request."""
    if not hasattr(g,"_site_settings"):
        g._site_settings=get_settings()
    return g._site_settings
EMAIL_RE=re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
LOGIN_MAX_ATTEMPTS=5
LOGIN_WINDOW_SEC=900
LOGIN_LOCK_SEC=300
_LOGIN_ATTEMPTS={}

def get_csrf_token():
    """Return the active session CSRF token, creating one if absent."""
    token=session.get("_csrf_token")
    if not token:
        token=secrets.token_urlsafe(32)
        session["_csrf_token"]=token
    return token

def validate_password_strength(pw):
    """Enforce baseline password policy (min 8 chars, at least 1 letter and 1 digit)."""
    if not pw or len(pw)<8 or not re.search(r"[A-Za-z]",pw) or not re.search(r"\d",pw):
        raise ValueError("Password minimal 8 karakter dan wajib mengandung huruf serta angka.")

def _login_keys(ip, email):
    return [f"pair:{ip}|{email}", f"ip:{ip}"]

def _is_login_locked(ip, email):
    now=time.time()
    for key in _login_keys(ip, email):
        entry=_LOGIN_ATTEMPTS.get(key)
        if not entry:
            continue
        if entry["locked_until"]>now:
            return True
        if now-entry["first_fail"]>LOGIN_WINDOW_SEC:
            _LOGIN_ATTEMPTS.pop(key,None)
    return False

def _record_failed_login(ip, email):
    now=time.time()
    limits={f"pair:{ip}|{email}":LOGIN_MAX_ATTEMPTS, f"ip:{ip}":LOGIN_MAX_ATTEMPTS*3}
    for key,max_tries in limits.items():
        entry=_LOGIN_ATTEMPTS.get(key)
        if not entry or now-entry["first_fail"]>LOGIN_WINDOW_SEC:
            entry={"count":0,"first_fail":now,"locked_until":0.0}
        entry["count"]+=1
        if entry["count"]>=max_tries:
            entry["locked_until"]=now+LOGIN_LOCK_SEC
        _LOGIN_ATTEMPTS[key]=entry

def _clear_login_attempts(ip, email):
    _LOGIN_ATTEMPTS.pop(f"pair:{ip}|{email}",None)
    _LOGIN_ATTEMPTS.pop(f"ip:{ip}",None)

@app.before_request
def enforce_csrf():
    if request.method not in ("POST","PUT","PATCH","DELETE"):
        return None
    expected=session.get("_csrf_token","")
    sent=request.headers.get("X-CSRF-Token") or request.form.get("csrf_token","")
    if not expected or not sent or not hmac.compare_digest(expected,sent):
        if request.is_json:
            return jsonify({"error":"Sesi keamanan tidak valid. Muat ulang halaman dan coba lagi."}),400
        return "Permintaan tidak valid (token keamanan tidak cocok). Muat ulang halaman dan coba lagi.",400

@app.after_request
def set_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options","nosniff")
    response.headers.setdefault("X-Frame-Options","SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy","strict-origin-when-cross-origin")
    return response

def save_uploaded_image(file_storage, subfolder):
    """Validate and save an uploaded image under static/uploads/<subfolder>, returning its relative static path."""
    if not file_storage or not file_storage.filename:
        return None
    clean_name=secure_filename(file_storage.filename)
    ext=os.path.splitext(clean_name)[1].lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise ValueError("Format gambar harus PNG, JPG, JPEG, atau WEBP.")
    target_dir=os.path.join(UPLOAD_ROOT, subfolder)
    os.makedirs(target_dir, exist_ok=True)
    filename=f"{uuid.uuid4().hex}{ext}"
    file_storage.save(os.path.join(target_dir, filename))
    return f"uploads/{subfolder}/{filename}"

def delete_uploaded_image(rel_path):
    """Safely remove an image previously saved inside static/uploads/."""
    if not rel_path or not rel_path.startswith("uploads/"):
        return
    static_root=os.path.abspath(os.path.join(BASE_DIR,"static"))
    full_path=os.path.abspath(os.path.join(static_root, rel_path))
    if full_path.startswith(static_root+os.sep) and os.path.isfile(full_path):
        os.remove(full_path)

def parse_rupiah(raw):
    """Ubah input nominal rupiah ('350000', '350.000', 'Rp 350.000', '350,000') menjadi int.
    Raise ValueError bila kosong atau tidak mengandung angka."""
    text=str(raw or "").strip().lower().replace("rp","")
    text=re.sub(r"[,.]00$","",text.replace(" ",""))  # buang desimal ',00' / '.00'
    if not text or not re.fullmatch(r"[0-9.,]+",text):
        raise ValueError("Nominal harus berupa angka, misalnya 350000 atau 350.000.")
    return int(re.sub(r"[.,]","",text))

def parse_year_range(raw_start, raw_end):
    """Parse optional start/end years and validate ordering."""
    try:
        start=int(raw_start) if raw_start and str(raw_start).strip() else None
        end=int(raw_end) if raw_end and str(raw_end).strip() else None
    except (TypeError,ValueError):
        raise ValueError("Tahun kendaraan harus berupa angka, misalnya 2020.")
    if start is not None and end is not None and start>end:
        raise ValueError("Tahun awal tidak boleh lebih besar dari tahun akhir.")
    return start, end

@app.template_filter("booking_status_label")
def booking_status_label(status):
    if status=="menunggu":return "Menunggu Konfirmasi"
    return status.replace("_"," ").capitalize()

def db():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; c.execute("PRAGMA foreign_keys=ON"); return c

def init_db():
    c=db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT,nama TEXT,email TEXT UNIQUE,no_hp TEXT,password_hash TEXT,role TEXT DEFAULT 'user',status TEXT DEFAULT 'aktif',created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS categories(id INTEGER PRIMARY KEY AUTOINCREMENT,nama TEXT UNIQUE,deskripsi TEXT DEFAULT '');
    CREATE TABLE IF NOT EXISTS services(id INTEGER PRIMARY KEY AUTOINCREMENT,category_id INTEGER,nama TEXT,deskripsi TEXT,spesifikasi TEXT,harga_min INTEGER,harga_max INTEGER,durasi TEXT,garansi TEXT,status TEXT DEFAULT 'aktif',photo TEXT DEFAULT '',FOREIGN KEY(category_id) REFERENCES categories(id));
    CREATE TABLE IF NOT EXISTS vehicles(id INTEGER PRIMARY KEY AUTOINCREMENT,jenis TEXT,merek TEXT,model TEXT,tahun_awal INTEGER,tahun_akhir INTEGER);
    CREATE TABLE IF NOT EXISTS compatibility(service_id INTEGER,vehicle_id INTEGER,PRIMARY KEY(service_id,vehicle_id),FOREIGN KEY(service_id) REFERENCES services(id) ON DELETE CASCADE,FOREIGN KEY(vehicle_id) REFERENCES vehicles(id) ON DELETE CASCADE);
    CREATE TABLE IF NOT EXISTS bookings(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER,service_id INTEGER,vehicle_id INTEGER,tanggal TEXT,jam TEXT,catatan TEXT,status TEXT DEFAULT 'menunggu',alasan TEXT DEFAULT '',created_at TEXT DEFAULT CURRENT_TIMESTAMP,FOREIGN KEY(user_id) REFERENCES users(id),FOREIGN KEY(service_id) REFERENCES services(id),FOREIGN KEY(vehicle_id) REFERENCES vehicles(id));
    CREATE TABLE IF NOT EXISTS favorites(user_id INTEGER,service_id INTEGER,created_at TEXT DEFAULT CURRENT_TIMESTAMP,PRIMARY KEY(user_id,service_id),FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,FOREIGN KEY(service_id) REFERENCES services(id) ON DELETE CASCADE);
    CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT,booking_id INTEGER UNIQUE,user_id INTEGER,service_id INTEGER,rating INTEGER,komentar TEXT,status TEXT DEFAULT 'menunggu',created_at TEXT DEFAULT CURRENT_TIMESTAMP,FOREIGN KEY(booking_id) REFERENCES bookings(id),FOREIGN KEY(user_id) REFERENCES users(id),FOREIGN KEY(service_id) REFERENCES services(id));
    CREATE TABLE IF NOT EXISTS faqs(id INTEGER PRIMARY KEY AUTOINCREMENT,pertanyaan TEXT,jawaban TEXT,kategori TEXT DEFAULT 'Umum');
    CREATE TABLE IF NOT EXISTS recommendations(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER,vehicle_id INTEGER,kebutuhan TEXT,budget INTEGER,hasil TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS transactions(id INTEGER PRIMARY KEY AUTOINCREMENT,booking_id INTEGER,service_id INTEGER,vehicle_id INTEGER,total INTEGER,tanggal TEXT,created_by INTEGER);
    CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER,aksi TEXT,entitas TEXT,entitas_id INTEGER,waktu TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS model_versions(id INTEGER PRIMARY KEY AUTOINCREMENT,versi TEXT,algoritma TEXT,metrik TEXT,trained_at TEXT DEFAULT CURRENT_TIMESTAMP,active INTEGER DEFAULT 1);
    CREATE TABLE IF NOT EXISTS gallery(id INTEGER PRIMARY KEY AUTOINCREMENT,service_id INTEGER,judul TEXT NOT NULL,kendaraan TEXT DEFAULT '',tahap TEXT DEFAULT 'Sesudah Pengerjaan',deskripsi TEXT DEFAULT '',photo TEXT NOT NULL,status TEXT DEFAULT 'aktif',created_at TEXT DEFAULT CURRENT_TIMESTAMP,FOREIGN KEY(service_id) REFERENCES services(id) ON DELETE SET NULL);
    """)
    if c.execute("SELECT COUNT(*) FROM users").fetchone()[0]==0:
        c.execute("INSERT INTO users(nama,email,no_hp,password_hash,role) VALUES(?,?,?,?,?)",("Pemilik Wira","owner@wira.local","081215221829",generate_password_hash("OwnerWira123!"),"owner"))
        c.execute("INSERT INTO users(nama,email,no_hp,password_hash,role) VALUES(?,?,?,?,?)",("Admin Wira","admin@wira.local","081215221829",generate_password_hash("AdminWira123!"),"admin"))
        c.execute("INSERT INTO users(nama,email,no_hp,password_hash,role) VALUES(?,?,?,?,?)",("Pelanggan Contoh","user@wira.local","081200000001",generate_password_hash("UserWira123!"),"user"))
        cats=["Retrofit & Projector","Upgrade LED","Lampu Sein & DRL"]
        for x in cats:c.execute("INSERT INTO categories(nama,deskripsi) VALUES(?,?)",(x,"Layanan modifikasi dan peningkatan pencahayaan"))
        sample=[
          (1,"Retrofit Projector","Pemasangan projector untuk pola cahaya lebih fokus. Konsultasikan kondisi reflektor terlebih dahulu.","Projector sesuai kebutuhan kendaraan","Rp350.000–Rp900.000","1–2 hari","Konfirmasi saat konsultasi"),
          (1,"Upgrade Bi-LED","Upgrade pencahayaan dengan modul Bi-LED. Pilihan komponen dan harga menyesuaikan kendaraan.","Pilihan modul dan pemasangan","Rp650.000–Rp1.800.000","1–2 hari","Konfirmasi saat konsultasi"),
          (2,"Upgrade LED Headlamp","Penggantian lampu utama ke LED sesuai tipe soket dan sistem kelistrikan.","Cek kompatibilitas sebelum pemasangan","Rp150.000–Rp500.000","1–3 jam","Konfirmasi saat konsultasi"),
          (3,"Lampu DRL","Pemasangan daytime running light dengan penempatan yang disesuaikan kendaraan.","Model dan warna mengikuti ketersediaan","Rp200.000–Rp700.000","3–6 jam","Konfirmasi saat konsultasi"),
          (3,"Modifikasi Lampu Sein","Pemasangan atau perapian lampu sein sesuai kebutuhan.","Konsultasi desain sebelum pengerjaan","Rp100.000–Rp450.000","2–5 jam","Konfirmasi saat konsultasi")]
        for cat,nama,desc,spek,harga,dur,gar in sample:
            lo,hi=[int(re.sub(r"\D","",s)) for s in harga.split("–")]
            c.execute("INSERT INTO services(category_id,nama,deskripsi,spesifikasi,harga_min,harga_max,durasi,garansi) VALUES(?,?,?,?,?,?,?,?)",(cat,nama,desc,spek,lo,hi,dur,gar))
        vehicles=[("Motor","Honda","Vario 150",2015,2022),("Motor","Honda","Beat",2016,2025),("Motor","Yamaha","NMAX",2015,2025),("Mobil","Toyota","Avanza",2012,2025),("Mobil","Honda","Brio",2012,2025)]
        for v in vehicles:c.execute("INSERT INTO vehicles(jenis,merek,model,tahun_awal,tahun_akhir) VALUES(?,?,?,?,?)",v)
        for sid in range(1,6):
            for vid in range(1,6): c.execute("INSERT OR IGNORE INTO compatibility VALUES(?,?)",(sid,vid))
        faqs=[
         ("Berapa harga pemasangan projector?","Kisaran harga ada di katalog dan dapat berubah mengikuti tipe kendaraan serta komponen. Silakan pilih layanan untuk melihat estimasi.","Harga"),
         ("Di mana lokasi Wira Custom?","Wira Custom berlokasi di Jalan Menteri Supeno, Wiradadi, Sokaraja.","Lokasi"),
         ("Jam buka bengkel kapan?","Jam operasional perlu dikonfirmasi langsung melalui WhatsApp sebelum berkunjung.","Jam buka"),
         ("Berapa lama pengerjaan?","Estimasi durasi tersedia di detail layanan. Waktu aktual mengikuti antrean dan kondisi kendaraan.","Pengerjaan"),
         ("Apakah ada garansi?","Ketentuan garansi dikonfirmasi untuk setiap layanan saat konsultasi dan sebelum pengerjaan.","Garansi")]
        for f in faqs:c.execute("INSERT INTO faqs(pertanyaan,jawaban,kategori) VALUES(?,?,?)",f)
        c.execute("INSERT INTO model_versions(versi,algoritma,metrik) VALUES('v1.0','TF-IDF + cosine similarity','Belum dievaluasi dengan data uji nyata')")
    for k,v in DEFAULT_SETTINGS.items():
        c.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)",(k,v))
    migrate_ml_schema(c)
    sync_catalog_services(c)
    sync_catalog_products(c)
    c.commit(); c.close()

def migrate_ml_schema(c):
    """Tambahan skema untuk fitur ML (aman dijalankan berulang)."""
    cols={r["name"] for r in c.execute("PRAGMA table_info(services)").fetchall()}
    if "kode" not in cols:
        c.execute("ALTER TABLE services ADD COLUMN kode TEXT")
    for tbl in ("vehicles","faqs"):
        if "status" not in {r["name"] for r in c.execute(f"PRAGMA table_info({tbl})").fetchall()}:
            c.execute(f"ALTER TABLE {tbl} ADD COLUMN status TEXT DEFAULT 'aktif'")
    c.execute("CREATE TABLE IF NOT EXISTS chat_logs(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER,pertanyaan TEXT,intent TEXT,keyakinan REAL,mode TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
    if "label" not in {r["name"] for r in c.execute("PRAGMA table_info(chat_logs)").fetchall()}:
        c.execute("ALTER TABLE chat_logs ADD COLUMN label TEXT")
    c.execute("""CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY AUTOINCREMENT,kode TEXT UNIQUE,lini TEXT,kategori TEXT,nama TEXT,merk TEXT DEFAULT '',
        spesifikasi TEXT DEFAULT '',peruntukan TEXT DEFAULT '',satuan TEXT DEFAULT '',catatan TEXT DEFAULT '',stok INTEGER DEFAULT 0,harga_modal INTEGER DEFAULT 0,
        harga_jual INTEGER DEFAULT 0,kode_jasa TEXT DEFAULT '',jasa INTEGER DEFAULT 0,waktu TEXT DEFAULT '',kendaraan TEXT DEFAULT 'Motor & Mobil',
        motor INTEGER DEFAULT 1,mobil INTEGER DEFAULT 1,photo TEXT DEFAULT '',status TEXT DEFAULT 'aktif')""")
    c.execute("""CREATE TABLE IF NOT EXISTS packages(id INTEGER PRIMARY KEY AUTOINCREMENT,kode TEXT UNIQUE,lini TEXT,nama TEXT,kendaraan TEXT,motor INTEGER DEFAULT 1,
        mobil INTEGER DEFAULT 1,komposisi TEXT DEFAULT '',rincian TEXT DEFAULT '',waktu TEXT DEFAULT '',modal INTEGER DEFAULT 0,harga_normal INTEGER DEFAULT 0,
        harga_paket INTEGER DEFAULT 0,kode_jasa TEXT DEFAULT '',photo TEXT DEFAULT '',status TEXT DEFAULT 'aktif')""")

CATALOG_VEHICLES=[("Motor","Honda","Scoopy",2017,2025),("Motor","Honda","PCX 160",2021,2025),("Motor","Yamaha","Mio",2012,2025),
    ("Motor","Yamaha","Aerox",2017,2025),("Motor","Honda","Supra X 125",2010,2025),("Mobil","Toyota","Innova",2010,2025),("Mobil","Toyota","Agya",2013,2025)]

def sync_catalog_services(c):
    """Impor jasa pemasangan dari dataset Excel ke tabel services (berdasar kolom kode).

    Saat impor pertama, layanan contoh lama (tanpa kode) yang belum pernah di-booking
    dinonaktifkan agar katalog di website sesuai data bengkel."""
    try:
        catalog=load_catalog_services()
    except Exception as exc:  # dataset hilang/rusak tidak boleh mematikan aplikasi
        app.logger.warning("Gagal membaca dataset jasa: %s",exc);return
    first_import=c.execute("SELECT COUNT(*) FROM services WHERE kode IS NOT NULL").fetchone()[0]==0
    for jenis,merek,model,ta,tb in CATALOG_VEHICLES:
        if not c.execute("SELECT 1 FROM vehicles WHERE merek=? AND model=?",(merek,model)).fetchone():
            c.execute("INSERT INTO vehicles(jenis,merek,model,tahun_awal,tahun_akhir) VALUES(?,?,?,?,?)",(jenis,merek,model,ta,tb))
    cat_names={"Lampu":"Pemasangan Lampu","Skotlet":"Skotlet & Wrapping"}
    cat_ids={}
    for lini,nama in cat_names.items():
        c.execute("INSERT OR IGNORE INTO categories(nama,deskripsi) VALUES(?,?)",(nama,f"Jasa {nama.lower()} dari katalog Wira Custom"))
        cat_ids[lini]=c.execute("SELECT id FROM categories WHERE nama=?",(nama,)).fetchone()[0]
    vehicles=c.execute("SELECT id,jenis FROM vehicles").fetchall()
    for s in catalog.itertuples():
        if c.execute("SELECT 1 FROM services WHERE kode=?",(s.kode,)).fetchone():
            continue
        c.execute("INSERT INTO services(category_id,nama,deskripsi,spesifikasi,harga_min,harga_max,durasi,garansi,kode) VALUES(?,?,?,?,?,?,?,?,?)",
            (cat_ids[s.lini],s.nama,s.keterangan,f"Kode jasa {s.kode} · Kendaraan: {s.kendaraan} · Tarif standar Rp{s.tarif_standar:,}".replace(",","."),
             int(s.tarif_min),int(s.tarif_max),s.waktu,"Dikonfirmasi saat konsultasi",s.kode))
        sid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
        for v in vehicles:
            if v["jenis"] in s.kendaraan:
                c.execute("INSERT OR IGNORE INTO compatibility(service_id,vehicle_id) VALUES(?,?)",(sid,v["id"]))
    if first_import:
        c.execute("UPDATE services SET status='nonaktif' WHERE kode IS NULL AND id NOT IN (SELECT service_id FROM bookings)")
def sync_catalog_products(c):
    """Impor produk & paket dari dataset Excel ke database (hanya kode yang belum ada,
    sehingga perubahan admin seperti harga/stok/foto tidak tertimpa)."""
    try:
        products=load_catalog_products();packages=load_catalog_packages()
    except Exception as exc:
        app.logger.warning("Gagal membaca dataset produk: %s",exc);return
    for r in products.itertuples():
        c.execute("""INSERT OR IGNORE INTO products(kode,lini,kategori,nama,merk,spesifikasi,peruntukan,satuan,catatan,stok,harga_modal,harga_jual,
            kode_jasa,jasa,waktu,kendaraan,motor,mobil) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (r.kode,r.lini,r.kategori,r.nama,r.merk or "",r.spesifikasi or "",r.peruntukan or "",r.satuan or "",r.catatan or "",int(r.stok),
             int(r.harga_modal),int(r.harga_jual),r.kode_jasa or "",int(r.jasa),r.waktu or "",r.kendaraan,int(r.motor),int(r.mobil)))
    for r in packages.itertuples():
        kend=str(r.kendaraan)
        c.execute("""INSERT OR IGNORE INTO packages(kode,lini,nama,kendaraan,motor,mobil,komposisi,rincian,waktu,modal,harga_normal,harga_paket,kode_jasa)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",(r.kode,r.lini,r.nama,kend,int("Motor" in kend),int("Mobil" in kend),r.komposisi or "",
            r.rincian or "",r.waktu or "",int(r.modal),int(r.harga_normal),int(r.harga_paket),r.kode_jasa or ""))

init_db()

def current_user():
    uid=session.get("uid")
    if not uid:return None
    if getattr(g,"_current_user_uid",None)==uid and hasattr(g,"_current_user"):
        return g._current_user
    c=db(); u=c.execute("SELECT * FROM users WHERE id=? AND status='aktif'",(uid,)).fetchone(); c.close()
    g._current_user_uid=uid; g._current_user=u
    return u
def login_required(f):
    @wraps(f)
    def wrap(*a,**kw):
        if not current_user():flash("Silakan login terlebih dahulu.","warning");return redirect(url_for("login"))
        return f(*a,**kw)
    return wrap
def roles(*allowed):
    def dec(f):
        @wraps(f)
        def wrap(*a,**kw):
            u=current_user()
            if not u or u["role"] not in allowed:
                if u and u["role"]=="admin":
                    flash("Mengubah, menghapus, dan mengatur data hanya dapat dilakukan owner (super admin). Admin cukup menginput data.","warning")
                    return redirect(url_for("dashboard"))
                flash("Halaman ini memerlukan hak akses yang sesuai.","danger");return redirect(url_for("index"))
            return f(*a,**kw)
        return wrap
    return dec
def is_owner():
    u=current_user();return bool(u and u["role"]=="owner")
def initial_status():
    """Data master baru dari admin menunggu persetujuan owner; owner langsung aktif."""
    return "aktif" if is_owner() else "menunggu"
PENDING_NOTE=" Data menunggu persetujuan owner sebelum tampil di website."
def audit(aksi,entitas,eid=None):
    u=current_user()
    if u:
        c=db();c.execute("INSERT INTO audit(user_id,aksi,entitas,entitas_id) VALUES(?,?,?,?)",(u["id"],aksi,entitas,eid));c.commit();c.close()
@app.context_processor
def inject():
    return {"me":current_user(),"year":datetime.now().year,"csrf_token":get_csrf_token,"site":get_settings_cached()}
@app.route("/")
def index():
    c=db(); services=c.execute("SELECT s.*,cat.nama kategori FROM services s LEFT JOIN categories cat ON cat.id=s.category_id WHERE s.status='aktif' ORDER BY s.id DESC LIMIT 6").fetchall()
    reviews=c.execute("SELECT r.*,u.nama,s.nama layanan FROM reviews r JOIN users u ON u.id=r.user_id JOIN services s ON s.id=r.service_id WHERE r.status='disetujui' ORDER BY r.id DESC LIMIT 3").fetchall();c.close()
    return render_template("home.html",services=services,reviews=reviews)
@app.route("/register",methods=["GET","POST"])
def register():
    if request.method=="POST":
        nama=request.form.get("nama","").strip();email=request.form.get("email","").strip().lower();hp=request.form.get("no_hp","").strip();pw=request.form.get("password","")
        try:
            if not nama or not EMAIL_RE.match(email):
                raise ValueError("Lengkapi nama dan alamat email yang valid.")
            validate_password_strength(pw)
            c=db()
            try:
                c.execute("INSERT INTO users(nama,email,no_hp,password_hash,role) VALUES(?,?,?,?, 'user')",(nama,email,hp,generate_password_hash(pw)));c.commit()
                flash("Registrasi berhasil. Silakan masuk.","success");return redirect(url_for("login"))
            except sqlite3.IntegrityError:flash("Email sudah terdaftar.","danger")
            finally:c.close()
        except ValueError as exc:
            flash(str(exc),"danger")
    return render_template("auth.html",register=True)
@app.route("/login",methods=["GET","POST"])
def login():
    if request.method=="POST":
        email=request.form.get("email","").lower().strip()
        ip=request.remote_addr or "unknown"
        if _is_login_locked(ip,email):
            flash("Terlalu banyak percobaan login gagal. Coba lagi dalam beberapa menit.","danger")
            return render_template("auth.html",register=False),429
        c=db();u=c.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone();c.close()
        if u and u["status"]=="aktif" and check_password_hash(u["password_hash"],request.form.get("password","")):
            _clear_login_attempts(ip,email)
            session.clear()
            session.permanent=True
            session["uid"]=u["id"]
            session["_csrf_token"]=secrets.token_urlsafe(32)
            audit("login","users",u["id"])
            return redirect(url_for("dashboard"))
        _record_failed_login(ip,email)
        flash("Email atau kata sandi salah, atau akun tidak aktif.","danger")
    return render_template("auth.html",register=False)
@app.post("/logout")
def logout():session.clear();flash("Kamu sudah keluar.","info");return redirect(url_for("index"))
@app.route("/dashboard")
@login_required
def dashboard():
    u=current_user();c=db()
    if u["role"]=="user":
        rows=c.execute("SELECT b.*,s.nama layanan,v.model kendaraan FROM bookings b JOIN services s ON s.id=b.service_id JOIN vehicles v ON v.id=b.vehicle_id WHERE b.user_id=? ORDER BY b.id DESC",(u["id"],)).fetchall()
        fav=c.execute("SELECT COUNT(*) FROM favorites WHERE user_id=?",(u["id"],)).fetchone()[0]
        c.close();return render_template("dashboard_user.html",bookings=rows,fav=fav)
    site=get_settings(c)
    summary={
      "booking":c.execute("SELECT COUNT(*) FROM bookings").fetchone()[0],
      "menunggu":c.execute("SELECT COUNT(*) FROM bookings WHERE status='menunggu'").fetchone()[0],
      "hari_ini":c.execute("SELECT COUNT(*) FROM bookings WHERE date(created_at, ?)=?",("localtime",date.today().isoformat())).fetchone()[0],
      "ambang_booking_padat":site["ambang_booking_padat_int"],
      "layanan":c.execute("SELECT COUNT(*) FROM services WHERE status='aktif'").fetchone()[0],
      "user":c.execute("SELECT COUNT(*) FROM users WHERE role='user'").fetchone()[0],
      "pendapatan":c.execute("SELECT COALESCE(SUM(total),0) FROM transactions").fetchone()[0],
      "persetujuan":{k:c.execute(f"SELECT COUNT(*) FROM {t} WHERE status='menunggu'").fetchone()[0]
                     for k,t in (("produk","products"),("layanan","services"),("galeri","gallery"),("kendaraan","vehicles"),("faq","faqs"))}}
    latest=c.execute("SELECT b.*,u.nama pelanggan,s.nama layanan,v.model kendaraan FROM bookings b JOIN users u ON u.id=b.user_id JOIN services s ON s.id=b.service_id JOIN vehicles v ON v.id=b.vehicle_id ORDER BY b.id DESC LIMIT 8").fetchall()
    top=c.execute("SELECT s.nama,COUNT(t.id) jumlah FROM transactions t JOIN services s ON s.id=t.service_id GROUP BY s.id ORDER BY jumlah DESC LIMIT 5").fetchall()
    c.close()
    forecast=forecast_view() if u["role"]=="owner" else None
    return render_template("dashboard_staff.html",summary=summary,latest=latest,top=top,forecast=forecast)

def forecast_view():
    """Ringkasan prediksi booking mingguan untuk dashboard owner."""
    ml=get_ml(DB);fc=ml.forecast or {}
    if not fc.get("prediksi"):return None
    nxt=fc["prediksi"][0];last=fc["riwayat"][-1]["booking"] if fc.get("riwayat") else None
    metrics=ml.metrics.get("prediksi_booking",{})
    model_metrics=next((v for k,v in metrics.get("perbandingan_uji",{}).items() if k.endswith("(model)")),{})
    return {
        "berikut":nxt,"minggu_lalu":last,
        "perubahan":round((nxt["prediksi"]-last)/last*100,1) if last else None,
        "puncak":max(fc["prediksi"],key=lambda x:x["prediksi"]),
        "model":fc.get("model"),"mape":model_metrics.get("MAPE"),"dibuat":fc.get("dibuat"),
        "chart":{"riwayat":fc.get("riwayat",[])[-12:],"prediksi":fc["prediksi"]},
        "ada_data_aplikasi":metrics.get("minggu_data_aplikasi",0)>0,
    }
@app.get("/admin/dashboard/booking-stats")
@roles("admin","owner")
def dashboard_booking_stats():
    c=db()
    site=get_settings(c)
    stats={
      "hari_ini":c.execute("SELECT COUNT(*) FROM bookings WHERE date(created_at, ?)=?",("localtime",date.today().isoformat())).fetchone()[0],
      "booking":c.execute("SELECT COUNT(*) FROM bookings").fetchone()[0],
      "ambang_booking_padat":site["ambang_booking_padat_int"]}
    c.close()
    return jsonify(stats)
@app.route("/layanan")
def services():
    c=db();cat=request.args.get("kategori","");maxp=request.args.get("maks","")
    q="SELECT s.*,cat.nama kategori FROM services s LEFT JOIN categories cat ON cat.id=s.category_id WHERE s.status='aktif'";args=[]
    if cat:q+=" AND s.category_id=?";args.append(cat)
    try:
        maks=parse_rupiah(maxp) if maxp else None
    except ValueError:
        maks=None
    if maks is not None:q+=" AND s.harga_min<=?";args.append(maks)
    rows=c.execute(q+" ORDER BY s.id DESC",args).fetchall();cats=c.execute("SELECT * FROM categories WHERE id IN (SELECT category_id FROM services WHERE status='aktif') ORDER BY nama").fetchall()
    jumlah_produk=c.execute("SELECT (SELECT COUNT(*) FROM products WHERE status='aktif')+(SELECT COUNT(*) FROM packages WHERE status='aktif')").fetchone()[0];c.close()
    return render_template("services.html",services=rows,categories=cats,selected=cat,maxp=maxp,jumlah_produk=jumlah_produk)
@app.route("/layanan/<int:sid>")
def service_detail(sid):
    c=db();s=c.execute("SELECT s.*,cat.nama kategori FROM services s LEFT JOIN categories cat ON cat.id=s.category_id WHERE s.id=? AND s.status='aktif'",(sid,)).fetchone()
    if not s:c.close();return "Layanan tidak ditemukan",404
    rev=c.execute("SELECT r.*,u.nama FROM reviews r JOIN users u ON u.id=r.user_id WHERE r.service_id=? AND r.status='disetujui'",(sid,)).fetchall()
    compat=c.execute("SELECT v.* FROM compatibility cm JOIN vehicles v ON v.id=cm.vehicle_id WHERE cm.service_id=? AND v.status='aktif' ORDER BY v.jenis,v.merek,v.model",(sid,)).fetchall()
    u=current_user()
    is_fav=bool(u and c.execute("SELECT 1 FROM favorites WHERE user_id=? AND service_id=?",(u["id"],sid)).fetchone())
    c.close()
    return render_template("service_detail.html",s=s,reviews=rev,compat_vehicles=compat,is_fav=is_fav)
@app.route("/galeri")
def gallery():
    tahap=request.args.get("tahap","").strip()
    c=db()
    q="SELECT g.*,s.nama layanan FROM gallery g LEFT JOIN services s ON s.id=g.service_id WHERE g.status='aktif'"
    args=[]
    if tahap in GALLERY_STAGES:
        q+=" AND g.tahap=?"
        args.append(tahap)
    items=c.execute(q+" ORDER BY g.id DESC",args).fetchall()
    c.close()
    return render_template("gallery.html",items=items,tahap_filter=tahap,tahap_options=GALLERY_STAGES)
@app.route("/kontak")
def contact():return render_template("contact.html")
@app.route("/profil",methods=["GET","POST"])
@login_required
def profile():
    u=current_user()
    if request.method=="POST":
        action=request.form.get("action","profile")
        if action=="password":
            cur_pw=request.form.get("current_password","")
            new_pw=request.form.get("new_password","")
            conf_pw=request.form.get("confirm_password","")
            try:
                if not check_password_hash(u["password_hash"],cur_pw):
                    raise ValueError("Kata sandi saat ini tidak sesuai.")
                if new_pw!=conf_pw:
                    raise ValueError("Konfirmasi kata sandi baru tidak cocok.")
                validate_password_strength(new_pw)
                c=db();c.execute("UPDATE users SET password_hash=? WHERE id=?",(generate_password_hash(new_pw),u["id"]));c.commit();c.close()
                session["_csrf_token"]=secrets.token_urlsafe(32)
                audit("change_password","users",u["id"])
                flash("Kata sandi berhasil diperbarui.","success")
            except ValueError as exc:
                flash(str(exc),"danger")
            return redirect(url_for("profile"))
        nama=request.form.get("nama","").strip()
        no_hp=request.form.get("no_hp","").strip()
        if not nama:
            flash("Nama wajib diisi.","danger")
        else:
            c=db();c.execute("UPDATE users SET nama=?,no_hp=? WHERE id=?",(nama,no_hp,u["id"]));c.commit();c.close()
            audit("update_profile","users",u["id"])
            flash("Profil diperbarui.","success")
        return redirect(url_for("profile"))
    return render_template("profile.html")
@app.route("/booking/<int:sid>",methods=["GET","POST"])
@login_required
def booking(sid):
    u=current_user()
    if u["role"]!="user":flash("Booking hanya tersedia untuk akun pelanggan.","warning");return redirect(url_for("services"))
    c=db();s=c.execute("SELECT * FROM services WHERE id=? AND status='aktif'",(sid,)).fetchone()
    if not s:c.close();return "Layanan tidak ditemukan",404
    compat_vids={r["vehicle_id"] for r in c.execute("SELECT vehicle_id FROM compatibility WHERE service_id=?",(sid,)).fetchall()}
    vehicles=c.execute("SELECT * FROM vehicles WHERE status='aktif' ORDER BY jenis,merek,model").fetchall()
    if compat_vids:
        vehicles=[veh for veh in vehicles if veh["id"] in compat_vids]
    if request.method=="POST":
        v=request.form.get("vehicle");tanggal=request.form.get("tanggal");jam=request.form.get("jam");catatan=request.form.get("catatan","").strip()
        try:
            vid=int(v)
            if vid not in {veh["id"] for veh in vehicles}:raise ValueError()
            dt=date.fromisoformat(tanggal)
            if dt<date.today() or jam not in BOOKING_SLOTS:raise ValueError()
            exists=c.execute("SELECT id FROM bookings WHERE tanggal=? AND jam=? AND status IN ('menunggu','diterima','dijadwalkan_ulang')",(tanggal,jam)).fetchone()
            if exists:flash("Slot ini sudah terisi. Silakan pilih waktu lain.","danger")
            else:
                c.execute("INSERT INTO bookings(user_id,service_id,vehicle_id,tanggal,jam,catatan) VALUES(?,?,?,?,?,?)",(u["id"],sid,vid,tanggal,jam,catatan));c.commit();flash("Booking tercatat dengan status Menunggu. Hubungi bengkel untuk konfirmasi.","success");c.close();return redirect(url_for("dashboard"))
        except (ValueError,TypeError):flash("Tanggal atau kendaraan tidak valid.","danger")
    c.close();return render_template("booking.html",s=s,vehicles=vehicles,today=date.today().isoformat(),slots=BOOKING_SLOTS)
@app.route("/favorit")
@login_required
def favorites():
    c=db();rows=c.execute("SELECT s.*,cat.nama kategori FROM favorites f JOIN services s ON s.id=f.service_id LEFT JOIN categories cat ON cat.id=s.category_id WHERE f.user_id=?",(current_user()["id"],)).fetchall();c.close();return render_template("favorites.html",services=rows)
@app.post("/favorit/toggle/<int:sid>")
@login_required
def favorite_toggle(sid):
    u=current_user()
    if u["role"]!="user":
        flash("Fitur favorit hanya untuk akun pelanggan.","warning")
        return redirect(url_for("services"))
    c=db();exists=c.execute("SELECT 1 FROM favorites WHERE user_id=? AND service_id=?",(u["id"],sid)).fetchone()
    if exists:c.execute("DELETE FROM favorites WHERE user_id=? AND service_id=?",(u["id"],sid));flash("Layanan dihapus dari favorit.","info")
    else:c.execute("INSERT OR IGNORE INTO favorites(user_id,service_id) VALUES(?,?)",(u["id"],sid));flash("Layanan disimpan ke favorit.","success")
    c.commit();c.close();return redirect(request.referrer or url_for("services"))
@app.route("/ulasan/<int:bid>",methods=["GET","POST"])
@login_required
def review(bid):
    u=current_user();c=db();b=c.execute("SELECT * FROM bookings WHERE id=? AND user_id=? AND status='selesai'",(bid,u["id"])).fetchone()
    if not b:c.close();flash("Ulasan hanya tersedia setelah booking selesai.","warning");return redirect(url_for("dashboard"))
    existing=c.execute("SELECT * FROM reviews WHERE booking_id=?",(bid,)).fetchone()
    if request.method=="POST":
        try:r=int(request.form.get("rating"))
        except:r=0
        if 1<=r<=5:
            c.execute("INSERT OR REPLACE INTO reviews(booking_id,user_id,service_id,rating,komentar) VALUES(?,?,?,?,?)",(bid,u["id"],b["service_id"],r,request.form.get("komentar","")[:1000]));c.commit();flash("Ulasan dikirim untuk moderasi.","success");c.close();return redirect(url_for("dashboard"))
        flash("Pilih rating 1 sampai 5.","danger")
    c.close();return render_template("review.html",b=b,existing=existing)
@app.route("/rekomendasi",methods=["GET","POST"])
def recommend():
    """Rekomendasi produk/paket dari katalog dataset memakai model content-based (ml/recommender.py)."""
    c=db();vehicles=c.execute("SELECT * FROM vehicles WHERE status='aktif' ORDER BY jenis,merek,model").fetchall();results=[];explain="";over_budget=False
    if request.method=="POST":
        vid=request.form.get("vehicle");need=request.form.get("kebutuhan","").strip()[:500]
        try:budget=parse_rupiah(request.form.get("budget"))
        except ValueError:budget=0
        vehicle=c.execute("SELECT * FROM vehicles WHERE id=? AND status='aktif'",(vid,)).fetchone()
        if vehicle and need and budget>0:
            # Nama model kendaraan ikut dikirim karena relevan untuk ukuran skotlet (mis. Beat vs NMAX).
            results=get_ml(DB).recommend(f"{need} {vehicle['model']}",kendaraan=vehicle["jenis"],budget=budget,k=6)
            service_ids={r["kode"]:r["id"] for r in c.execute("SELECT id,kode FROM services WHERE status='aktif' AND kode IS NOT NULL").fetchall()}
            for r in results:
                r["service_id"]=service_ids.get(r["kode_jasa"])
            over_budget=bool(results and results[0]["over_budget"])
            if over_budget:
                explain="Belum ada item yang masuk budget. Berikut alternatif relevan dengan harga terdekat di atas budget sebagai bahan konsultasi."
            elif results:
                explain=f"Diurutkan berdasarkan kemiripan kebutuhan dengan katalog (TF-IDF + cosine similarity), sudah disaring untuk {vehicle['jenis'].lower()} dan total biaya terima beres maksimal Rp{budget:,.0f}.".replace(",",".")
            uid=current_user()["id"] if current_user() else None
            c.execute("INSERT INTO recommendations(user_id,vehicle_id,kebutuhan,budget,hasil) VALUES(?,?,?,?,?)",(uid,vehicle["id"],need,budget,json.dumps([r["kode"] for r in results])));c.commit()
            if not results:
                explain="Belum ada item katalog yang cocok. Coba jelaskan kebutuhan dengan kata lain atau konsultasi via WhatsApp."
        else:flash("Isi kendaraan, kebutuhan, dan budget dengan benar.","danger")
    c.close();return render_template("recommend.html",vehicles=vehicles,results=results,explain=explain,over_budget=over_budget)

def faq_match(question,faqs,threshold=0.6):
    """Cari FAQ buatan admin yang sangat mirip dengan pertanyaan (prioritas di atas model intent)."""
    if not faqs:return None
    texts=[f["pertanyaan"] for f in faqs]
    try:
        vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5)).fit(texts+[question])
        sims=cosine_similarity(vec.transform([question]),vec.transform(texts)).ravel()
    except ValueError:
        return None
    best=int(sims.argmax())
    return faqs[best]["jawaban"] if sims[best]>=threshold else None

def log_chat(question,intent,confidence,mode):
    u=current_user()
    c=db();c.execute("INSERT INTO chat_logs(user_id,pertanyaan,intent,keyakinan,mode) VALUES(?,?,?,?,?)",(u["id"] if u else None,question[:1000],intent,confidence,mode));c.commit();c.close()

def ask_llm(question,site,services,faqs):
    """Jawaban dari API chat-completions (opsional, hanya dipakai jika AI_API_KEY diatur)."""
    api_key=os.environ.get("AI_API_KEY","").strip()
    api_base=os.environ.get("AI_API_BASE","https://api.openai.com/v1").rstrip("/")
    model=os.environ.get("AI_MODEL","gpt-4o-mini")
    catalog="\n".join(f"- {s['nama']}: Rp{s['harga_min']:,.0f}-Rp{s['harga_max']:,.0f}; {s['deskripsi'] or ''}".replace(",",".") for s in services)
    knowledge="\n".join(f"- Q: {f['pertanyaan']}\n  A: {f['jawaban']}" for f in faqs)
    workshop_info=f"Nama bengkel: {site['nama_bengkel']}\nAlamat: {site['alamat']}\nJam operasional: {site['jam_buka']}\nWhatsApp: {site['whatsapp']}"
    history=session.get("chat_messages",[])[-10:]
    prompt={
        "model":model,
        "messages":[
            {"role":"system","content":f"Kamu adalah Wira Assistant, customer service {site['nama_bengkel']}. Jawab dalam bahasa Indonesia yang ramah, singkat, natural, dan profesional. Gunakan data berikut sebagai sumber utama. Jangan mengarang stok, waktu pengerjaan, harga akhir, atau ketersediaan. Jika belum yakin, sarankan konsultasi WhatsApp {site['whatsapp']}."},
            {"role":"system","content":f"Info bengkel:\n{workshop_info}\n\nTarif jasa:\n{catalog}\n\nKnowledge base:\n{knowledge}"},
            *history,
            {"role":"user","content":question}
        ],
        "temperature":0.4
    }
    req=urllib.request.Request(f"{api_base}/chat/completions",data=json.dumps(prompt).encode("utf-8"),
        headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(req,timeout=30) as response:
        data=json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()

@app.route("/chat",methods=["GET","POST"])
def chat():
    """Chatbot: FAQ admin -> model klasifikasi intent (ml/chatbot.py) -> LLM opsional -> WhatsApp."""
    api_configured=bool(os.environ.get("AI_API_KEY","").strip())
    if request.method=="POST":
        payload=request.get_json(silent=True) if request.is_json else request.form
        question=(payload.get("question","") if hasattr(payload,"get") else "").strip()[:1000]
        if not question:
            return jsonify({"error":"Pesan belum diisi."}),400
        c=db()
        services=c.execute("SELECT nama,harga_min,harga_max,deskripsi FROM services WHERE status='aktif' ORDER BY nama").fetchall()
        faqs=c.execute("SELECT pertanyaan,jawaban,kategori FROM faqs WHERE status='aktif' ORDER BY id").fetchall()
        site=get_settings(c)
        c.close()
        ml=get_ml(DB)
        intent,confidence=ml.classify(question)
        answer=None;mode="faq"
        # Lokasi & jam buka selalu diambil dari Pengaturan bengkel (sumber yang diperbarui admin),
        # topik lain memprioritaskan FAQ buatan admin.
        if not (intent in ("lokasi","jam_buka") and confidence>=0.6):
            answer=faq_match(question,faqs)
        if not answer:
            answer,intent,confidence=ml.chat(question,site);mode="ml"
        if not answer and api_configured:
            try:
                answer=ask_llm(question,site,services,faqs);mode="llm"
            except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError,json.JSONDecodeError,KeyError,IndexError) as exc:
                app.logger.warning("AI API request failed: %s",exc)
        if not answer:
            answer=ml.fallback(site);mode="fallback"
        log_chat(question,intent,round(confidence,4),mode)
        messages=session.get("chat_messages",[])
        messages.extend([{"role":"user","content":question},{"role":"assistant","content":answer}])
        session["chat_messages"]=messages[-12:]
        return jsonify({"answer":answer,"mode":mode,"intent":intent,"intent_label":INTENT_LABELS.get(intent,intent),"confidence":round(confidence,3)})
    me=current_user()
    return render_template("chat.html",ai_configured=api_configured,show_ml_debug=bool(me and me["role"] in ("admin","owner")))
def _parse_service_form(form):
    """Validate and extract service fields from an admin form submission."""
    try:
        cat_id=int(form["category_id"])
    except (KeyError,TypeError,ValueError):
        raise ValueError("Pilih kategori layanan.")
    try:
        harga_min=parse_rupiah(form.get("harga_min"))
        harga_max=parse_rupiah(form.get("harga_max"))
    except ValueError:
        raise ValueError("Harga minimum dan maksimum wajib diisi angka, misalnya 350000 atau 350.000.")
    nama=form.get("nama","").strip()
    deskripsi=form.get("deskripsi","").strip()
    spesifikasi=form.get("spesifikasi","").strip()
    durasi=form.get("durasi","").strip()
    garansi=form.get("garansi","").strip()
    if not nama or not deskripsi:
        raise ValueError("Nama layanan dan deskripsi wajib diisi.")
    if harga_max<harga_min:
        raise ValueError("Harga maksimum tidak boleh lebih kecil dari harga minimum.")
    return (cat_id,nama,deskripsi,spesifikasi,harga_min,harga_max,durasi,garansi)

def _sync_service_compatibility(c, service_id, vehicle_ids):
    """Replace compatible vehicle mappings for a service."""
    c.execute("DELETE FROM compatibility WHERE service_id=?",(service_id,))
    for vid in vehicle_ids:
        try:
            c.execute("INSERT OR IGNORE INTO compatibility(service_id,vehicle_id) VALUES(?,?)",(service_id,int(vid)))
        except (ValueError,TypeError):
            continue

@app.route("/admin/layanan",methods=["GET","POST"])
@roles("admin","owner")
def manage_services():
    c=db();cats=c.execute("SELECT * FROM categories").fetchall()
    vehicles=c.execute("SELECT * FROM vehicles WHERE status='aktif' ORDER BY jenis,merek,model").fetchall()
    if request.method=="POST":
        try:
            data=_parse_service_form(request.form)
            photo=save_uploaded_image(request.files.get("photo"),"services") or ""
            st=initial_status()
            c.execute("INSERT INTO services(category_id,nama,deskripsi,spesifikasi,harga_min,harga_max,durasi,garansi,photo,status) VALUES(?,?,?,?,?,?,?,?,?,?)",(*data,photo,st))
            sid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
            _sync_service_compatibility(c,sid,request.form.getlist("vehicle_ids"))
            c.commit();audit("create","services",sid);flash("Layanan ditambahkan."+(PENDING_NOTE if st=="menunggu" else ""),"success")
        except ValueError as exc:
            flash(str(exc) or "Periksa kembali data layanan dan nominal harga.","danger")
        except Exception:
            flash("Periksa kembali data layanan dan nominal harga.","danger")
        c.close();return redirect(url_for("manage_services"))
    rows=c.execute("SELECT s.*,cat.nama kategori,(SELECT COUNT(*) FROM compatibility cm WHERE cm.service_id=s.id) jumlah_kendaraan FROM services s LEFT JOIN categories cat ON cat.id=s.category_id ORDER BY s.id DESC").fetchall()
    c.close();return render_template("manage_services.html",services=rows,categories=cats,vehicles=vehicles)

@app.route("/admin/layanan/<int:sid>/edit",methods=["GET","POST"])
@roles("owner")
def edit_service(sid):
    c=db()
    service=c.execute("SELECT * FROM services WHERE id=?",(sid,)).fetchone()
    if not service:
        c.close();return "Layanan tidak ditemukan",404
    cats=c.execute("SELECT * FROM categories").fetchall()
    vehicles=c.execute("SELECT * FROM vehicles WHERE status='aktif' ORDER BY jenis,merek,model").fetchall()
    if request.method=="POST":
        try:
            data=_parse_service_form(request.form)
            photo=service["photo"] or ""
            if request.form.get("remove_photo")=="1":
                delete_uploaded_image(photo)
                photo=""
            new_photo=save_uploaded_image(request.files.get("photo"),"services")
            if new_photo:
                delete_uploaded_image(photo)
                photo=new_photo
            c.execute("UPDATE services SET category_id=?,nama=?,deskripsi=?,spesifikasi=?,harga_min=?,harga_max=?,durasi=?,garansi=?,photo=? WHERE id=?",(*data,photo,sid))
            _sync_service_compatibility(c,sid,request.form.getlist("vehicle_ids"))
            c.commit();audit("update","services",sid);flash("Layanan berhasil diperbarui.","success")
            c.close();return redirect(url_for("manage_services"))
        except ValueError as exc:
            flash(str(exc) or "Periksa kembali data layanan dan nominal harga.","danger")
        except Exception:
            flash("Periksa kembali data layanan dan nominal harga.","danger")
    compat_ids={r["vehicle_id"] for r in c.execute("SELECT vehicle_id FROM compatibility WHERE service_id=?",(sid,)).fetchall()}
    c.close()
    return render_template("edit_service.html",s=service,categories=cats,vehicles=vehicles,compat_ids=compat_ids)
@app.post("/admin/layanan/<int:sid>/status")
@roles("owner")
def service_status(sid):
    c=db();c.execute("UPDATE services SET status=CASE WHEN status='aktif' THEN 'nonaktif' ELSE 'aktif' END WHERE id=?",(sid,));c.commit();c.close();audit("toggle_status","services",sid);flash("Status layanan diperbarui.","success");return redirect(url_for("manage_services"))
@app.route("/admin/booking")
@roles("admin","owner")
def manage_bookings():
    c=db();rows=c.execute("SELECT b.*,u.nama pelanggan,u.no_hp,s.nama layanan,v.jenis,v.merek,v.model FROM bookings b JOIN users u ON u.id=b.user_id JOIN services s ON s.id=b.service_id JOIN vehicles v ON v.id=b.vehicle_id ORDER BY b.id DESC").fetchall();c.close();return render_template("manage_bookings.html",bookings=rows)
@app.post("/admin/booking/<int:bid>")
@roles("admin","owner")
def booking_update(bid):
    status=request.form.get("status");allowed=["diterima","ditolak","dijadwalkan_ulang","selesai"]
    if status not in allowed:flash("Status tidak valid.","danger");return redirect(url_for("manage_bookings"))
    reason=request.form.get("alasan","").strip();tanggal=request.form.get("tanggal","").strip();jam=request.form.get("jam","").strip()
    c=db();b=c.execute("SELECT * FROM bookings WHERE id=?",(bid,)).fetchone()
    if not b:c.close();return "Booking tidak ditemukan",404
    if status=="ditolak" and not reason:flash("Alasan wajib diisi jika menolak booking.","danger");c.close();return redirect(url_for("manage_bookings"))
    if status=="dijadwalkan_ulang":
        if not tanggal or not jam:
            flash("Tanggal dan jam baru wajib diisi untuk jadwal ulang.","danger");c.close();return redirect(url_for("manage_bookings"))
        try:
            if date.fromisoformat(tanggal)<date.today():
                raise ValueError("Tanggal jadwal ulang tidak boleh di masa lalu.")
        except ValueError:
            flash("Tanggal jadwal ulang tidak valid atau sudah lewat.","danger");c.close();return redirect(url_for("manage_bookings"))
        conflict=c.execute("SELECT id FROM bookings WHERE id!=? AND tanggal=? AND jam=? AND status IN ('menunggu','diterima','dijadwalkan_ulang')",(bid,tanggal,jam)).fetchone()
        if conflict:
            flash("Slot jadwal ulang sudah terisi oleh booking lain. Silakan pilih waktu lain.","danger");c.close();return redirect(url_for("manage_bookings"))
        c.execute("UPDATE bookings SET status=?,tanggal=?,jam=?,alasan=? WHERE id=?",(status,tanggal,jam,reason,bid))
    else:
        c.execute("UPDATE bookings SET status=?,alasan=? WHERE id=?",(status,reason,bid))
    extra_msg=""
    if status=="selesai":
        existing_trx=c.execute("SELECT id FROM transactions WHERE booking_id=?",(bid,)).fetchone()
        if existing_trx:
            extra_msg=" Transaksi untuk booking ini sudah tercatat sebelumnya."
        else:
            harga_row=c.execute("SELECT harga_min FROM services WHERE id=?",(b["service_id"],)).fetchone()
            nominal=harga_row["harga_min"] if harga_row else 0
            c.execute("INSERT INTO transactions(booking_id,service_id,vehicle_id,total,tanggal,created_by) VALUES(?,?,?,?,?,?)",(bid,b["service_id"],b["vehicle_id"],nominal,date.today().isoformat(),current_user()["id"]))
    c.commit();c.close();audit("update_status","bookings",bid);flash(f"Status booking diperbarui.{extra_msg}","success");return redirect(url_for("manage_bookings"))
@app.route("/admin/ulasan")
@roles("admin","owner")
def moderate_reviews():
    c=db();rows=c.execute("SELECT r.*,u.nama,s.nama layanan FROM reviews r JOIN users u ON u.id=r.user_id JOIN services s ON s.id=r.service_id ORDER BY r.id DESC").fetchall();c.close();return render_template("reviews_admin.html",reviews=rows)
@app.post("/admin/ulasan/<int:rid>")
@roles("admin","owner")
def review_status(rid):
    val=request.form.get("status")
    if val not in ("disetujui","ditolak"):return redirect(url_for("moderate_reviews"))
    c=db();c.execute("UPDATE reviews SET status=? WHERE id=?",(val,rid));c.commit();c.close();audit("moderate","reviews",rid);return redirect(url_for("moderate_reviews"))
@app.route("/owner/akun",methods=["GET","POST"])
@roles("owner")
def accounts():
    c=db()
    if request.method=="POST":
        nama=request.form.get("nama","").strip()
        email=request.form.get("email","").lower().strip()
        no_hp=request.form.get("no_hp","").strip()
        pw=request.form.get("password","")
        try:
            if not nama or not EMAIL_RE.match(email):
                raise ValueError("Nama dan alamat email admin harus valid.")
            validate_password_strength(pw)
            c.execute("INSERT INTO users(nama,email,no_hp,password_hash,role) VALUES(?,?,?,?,?)",(nama,email,no_hp,generate_password_hash(pw),"admin"))
            uid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
            c.commit();audit("create_admin","users",uid);flash("Akun admin dibuat.","success")
        except ValueError as exc:
            flash(str(exc),"danger")
        except sqlite3.IntegrityError:
            flash("Gagal membuat akun. Email sudah terdaftar.","danger")
        c.close();return redirect(url_for("accounts"))
    users=c.execute("SELECT id,nama,email,no_hp,role,status,created_at FROM users ORDER BY id").fetchall();c.close();return render_template("accounts.html",users=users)
@app.post("/owner/akun/<int:uid>")
@roles("owner")
def account_status(uid):
    if uid==current_user()["id"]:flash("Akun yang sedang digunakan tidak dapat dinonaktifkan.","warning")
    else:
        c=db();c.execute("UPDATE users SET status=CASE WHEN status='aktif' THEN 'nonaktif' ELSE 'aktif' END WHERE id=? AND role='admin'",(uid,));c.commit();c.close();audit("toggle_user","users",uid)
    return redirect(url_for("accounts"))
def _fetch_transaction_report_rows(c):
    """Fetch all transactions (both booking-linked and manual) with readable labels."""
    return c.execute("""
        SELECT t.id,t.tanggal,t.total,t.booking_id,
               COALESCE(s.nama,'Layanan dihapus') AS layanan,
               COALESCE(v.jenis,'') AS jenis,
               COALESCE(v.merek,'') AS merek,
               COALESCE(v.model,'') AS model,
               COALESCE(u.nama,'Walk-in / Manual') AS pelanggan
        FROM transactions t
        LEFT JOIN services s ON s.id=t.service_id
        LEFT JOIN vehicles v ON v.id=t.vehicle_id
        LEFT JOIN bookings b ON b.id=t.booking_id
        LEFT JOIN users u ON u.id=b.user_id
        ORDER BY t.tanggal DESC, t.id DESC
    """).fetchall()

@app.route("/owner/laporan")
@roles("owner")
def report():
    c=db()
    rows=_fetch_transaction_report_rows(c)
    by=c.execute("SELECT COALESCE(s.nama,'Layanan dihapus') AS nama,COUNT(*) jumlah,SUM(t.total) pendapatan FROM transactions t LEFT JOIN services s ON s.id=t.service_id GROUP BY t.service_id ORDER BY jumlah DESC").fetchall()
    c.close()
    return render_template("report.html",rows=rows,by=by)
@app.route("/owner/export.csv")
@roles("owner")
def export_csv():
    import csv,io
    c=db()
    rows=_fetch_transaction_report_rows(c)
    c.close()
    from flask import Response
    out=io.StringIO();w=csv.writer(out);w.writerow(["ID","Tanggal","Layanan","Jenis","Merek","Model","Pelanggan","Total"])
    w.writerows([(r["id"],r["tanggal"],r["layanan"],r["jenis"],r["merek"],r["model"],r["pelanggan"],r["total"]) for r in rows])
    return Response("\ufeff"+out.getvalue(),mimetype="text/csv",headers={"Content-Disposition":"attachment; filename=laporan-wira.csv"})
@app.route("/owner/audit")
@roles("owner")
def audit_page():
    c=db();rows=c.execute("SELECT a.*,u.nama,u.email FROM audit a LEFT JOIN users u ON u.id=a.user_id ORDER BY a.id DESC LIMIT 200").fetchall();c.close();return render_template("audit.html",rows=rows)
@app.route("/owner/model")
@roles("owner")
def model_page():
    """Panel ML owner: metrik ketiga model, prediksi booking, riwayat versi, log chatbot."""
    ml=get_ml(DB);c=db()
    versions=c.execute("SELECT * FROM model_versions ORDER BY id DESC LIMIT 8").fetchall()
    stats={
        "rekomendasi":c.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0],
        "chat":c.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0],
        "booking_riil":c.execute("SELECT COUNT(*) FROM bookings WHERE status!='ditolak'").fetchone()[0],
    }
    intent_counts=c.execute("SELECT intent,COUNT(*) n FROM chat_logs GROUP BY intent ORDER BY n DESC").fetchall()
    low_conf=c.execute("SELECT * FROM chat_logs WHERE mode IN ('fallback','llm') ORDER BY id DESC LIMIT 10").fetchall()
    to_label=c.execute("SELECT * FROM chat_logs WHERE label IS NULL OR label='' ORDER BY (mode='fallback') DESC,keyakinan,id DESC LIMIT 15").fetchall()
    stats["berlabel"]=c.execute("SELECT COUNT(*) FROM chat_logs WHERE label IS NOT NULL AND label NOT IN ('','abaikan')").fetchone()[0]
    stats["belum_label"]=c.execute("SELECT COUNT(*) FROM chat_logs WHERE label IS NULL OR label=''").fetchone()[0]
    row=c.execute("SELECT value FROM settings WHERE key='data_riil_mulai'").fetchone()
    stats["data_riil_mulai"]=row["value"] if row else ""
    from ml.forecast import MIN_REAL_WEEKS, real_weeks_collected
    stats["minggu_riil"]=real_weeks_collected(DB);stats["min_minggu"]=MIN_REAL_WEEKS
    c.close()
    return render_template("model.html",m=ml.metrics,versions=versions,stats=stats,intent_counts=intent_counts,
        low_conf=low_conf,to_label=to_label,intent_labels=INTENT_LABELS,forecast=forecast_view())

@app.post("/owner/model/label")
@roles("owner")
def chat_label():
    """Owner memberi label intent pada pertanyaan pelanggan riil -> dipakai saat latih ulang chatbot."""
    allowed=set(INTENT_LABELS)|{"abaikan"};n=0;c=db()
    for key,val in request.form.items():
        if key.startswith("label_") and key[6:].isdigit() and val in allowed:
            n+=c.execute("UPDATE chat_logs SET label=? WHERE id=?",(val,int(key[6:]))).rowcount
    c.commit();c.close()
    if n:
        audit("label","chat_logs",n);flash(f"{n} pertanyaan diberi label. Tekan Latih ulang agar chatbot belajar dari data ini.","success")
    else:
        flash("Belum ada label yang dipilih.","warning")
    return redirect(url_for("model_page")+"#label-data")

@app.post("/owner/model/data-riil")
@roles("owner")
def real_data_start():
    """Tanggal mulai booking & transaksi aplikasi dianggap data riil untuk prediksi."""
    val=request.form.get("data_riil_mulai","").strip()
    if val:
        try:
            datetime.strptime(val,"%Y-%m-%d")
        except ValueError:
            flash("Format tanggal tidak valid.","danger");return redirect(url_for("model_page"))
    c=db();c.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('data_riil_mulai',?)",(val,))
    c.commit();c.close();audit("update","settings","data_riil_mulai")
    flash(("Booking dan transaksi sejak "+val+" akan dipakai sebagai data riil saat latih ulang.") if val else "Data riil aplikasi tidak dipakai untuk prediksi.","success")
    return redirect(url_for("model_page"))

@app.post("/owner/model/retrain")
@roles("owner")
def retrain():
    """Latih ulang semua model (chatbot, evaluasi rekomendasi, prediksi booking) lalu catat versinya."""
    try:
        m=get_ml(DB).retrain(DB)
    except Exception as exc:
        app.logger.exception("Retrain gagal")
        flash(f"Pelatihan ulang gagal: {exc}","danger");return redirect(url_for("model_page"))
    cb,rk,pb=m["chatbot"],m["rekomendasi"],m["prediksi_booking"]
    aktif=rk["varian"][rk["model_aktif"]]
    model_fc=next(v for k,v in pb["perbandingan_uji"].items() if k.endswith("(model)"))
    c=db();ver=c.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]+1
    c.execute("UPDATE model_versions SET active=0")
    c.execute("INSERT INTO model_versions(versi,algoritma,metrik,active) VALUES(?,?,?,1)",(f"v2.{ver}",
        f"Chatbot: {cb['model_terpilih']} · Rekomendasi: TF-IDF + sinonim · Prediksi: {pb['model_terpilih']}",
        f"Akurasi chatbot {cb['akurasi_uji']*100:.1f}% · NDCG@5 {aktif['ndcg']:.3f} · MAPE prediksi {model_fc['MAPE']:.1f}% · data riil: {cb.get('jumlah_pertanyaan_riil',0)} pertanyaan berlabel, {pb['minggu_data_aplikasi']} minggu booking aplikasi"))
    c.commit();c.close();audit("retrain","model_versions",ver)
    flash("Model berhasil dilatih ulang dan dievaluasi. Metrik terbaru ditampilkan di bawah.","success")
    return redirect(url_for("model_page"))
@app.route("/admin/galeri",methods=["GET","POST"])
@roles("admin","owner")
def manage_gallery():
    c=db()
    services_list=c.execute("SELECT id,nama FROM services ORDER BY nama").fetchall()
    if request.method=="POST":
        judul=request.form.get("judul","").strip()
        kendaraan=request.form.get("kendaraan","").strip()
        tahap=request.form.get("tahap","Sesudah Pengerjaan").strip()
        if tahap not in GALLERY_STAGES:
            tahap="Sesudah Pengerjaan"
        deskripsi=request.form.get("deskripsi","").strip()
        raw_sid=request.form.get("service_id","").strip()
        service_id=int(raw_sid) if raw_sid.isdigit() else None
        try:
            if not judul:
                raise ValueError("Judul dokumentasi wajib diisi.")
            photo=save_uploaded_image(request.files.get("photo"),"gallery")
            if not photo:
                raise ValueError("Pilih file foto untuk diunggah ke galeri.")
            st=initial_status()
            c.execute("INSERT INTO gallery(service_id,judul,kendaraan,tahap,deskripsi,photo,status) VALUES(?,?,?,?,?,?,?)",(service_id,judul,kendaraan,tahap,deskripsi,photo,st))
            gid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
            c.commit();audit("create","gallery",gid);flash("Foto galeri ditambahkan."+(PENDING_NOTE if st=="menunggu" else ""),"success")
        except ValueError as exc:
            flash(str(exc),"danger")
        c.close();return redirect(url_for("manage_gallery"))
    items=c.execute("SELECT g.*,s.nama layanan FROM gallery g LEFT JOIN services s ON s.id=g.service_id ORDER BY g.id DESC").fetchall()
    c.close()
    return render_template("manage_gallery.html",items=items,services=services_list,stages=GALLERY_STAGES)

@app.post("/admin/galeri/<int:gid>/edit")
@roles("owner")
def gallery_edit(gid):
    c=db();item=c.execute("SELECT * FROM gallery WHERE id=?",(gid,)).fetchone()
    if not item:
        c.close();return "Item galeri tidak ditemukan",404
    judul=request.form.get("judul","").strip()
    kendaraan=request.form.get("kendaraan","").strip()
    tahap=request.form.get("tahap","Sesudah Pengerjaan").strip()
    if tahap not in GALLERY_STAGES:
        tahap="Sesudah Pengerjaan"
    deskripsi=request.form.get("deskripsi","").strip()
    raw_sid=request.form.get("service_id","").strip()
    service_id=int(raw_sid) if raw_sid.isdigit() else None
    try:
        if not judul:
            raise ValueError("Judul dokumentasi wajib diisi.")
        photo=item["photo"]
        new_photo=save_uploaded_image(request.files.get("photo"),"gallery")
        if new_photo:
            delete_uploaded_image(photo)
            photo=new_photo
        c.execute("UPDATE gallery SET service_id=?,judul=?,kendaraan=?,tahap=?,deskripsi=?,photo=? WHERE id=?",(service_id,judul,kendaraan,tahap,deskripsi,photo,gid))
        c.commit();audit("update","gallery",gid);flash("Item galeri diperbarui.","success")
    except ValueError as exc:
        flash(str(exc),"danger")
    c.close();return redirect(url_for("manage_gallery"))

@app.post("/admin/galeri/<int:gid>/status")
@roles("owner")
def gallery_status(gid):
    c=db();c.execute("UPDATE gallery SET status=CASE WHEN status='aktif' THEN 'nonaktif' ELSE 'aktif' END WHERE id=?",(gid,));c.commit();c.close();audit("toggle_status","gallery",gid);flash("Status publikasi galeri diperbarui.","success");return redirect(url_for("manage_gallery"))

@app.post("/admin/galeri/<int:gid>/delete")
@roles("owner")
def gallery_delete(gid):
    c=db();item=c.execute("SELECT photo FROM gallery WHERE id=?",(gid,)).fetchone()
    if item:
        delete_uploaded_image(item["photo"])
        c.execute("DELETE FROM gallery WHERE id=?",(gid,))
        c.commit();audit("delete","gallery",gid);flash("Item galeri dihapus.","info")
    c.close();return redirect(url_for("manage_gallery"))

@app.route("/admin/faq",methods=["GET","POST"])
@roles("admin","owner")
def faq_admin():
    c=db()
    if request.method=="POST":
        q=request.form.get("pertanyaan","").strip();a=request.form.get("jawaban","").strip();kat=request.form.get("kategori","Umum").strip() or "Umum"
        if not q or not a:
            flash("Pertanyaan dan jawaban wajib diisi.","danger")
        else:
            st=initial_status()
            c.execute("INSERT INTO faqs(pertanyaan,jawaban,kategori,status) VALUES(?,?,?,?)",(q,a,kat,st))
            fid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
            c.commit();audit("create","faqs",fid);flash("FAQ ditambahkan."+(PENDING_NOTE.replace("tampil di website","dipakai chatbot") if st=="menunggu" else ""),"success")
        c.close();return redirect(url_for("faq_admin"))
    rows=c.execute("SELECT * FROM faqs ORDER BY id DESC").fetchall();c.close();return render_template("faq_admin.html",faqs=rows)
@app.post("/admin/faq/<int:fid>/edit")
@roles("owner")
def faq_edit(fid):
    q=request.form.get("pertanyaan","").strip();a=request.form.get("jawaban","").strip();kat=request.form.get("kategori","Umum").strip() or "Umum"
    if not q or not a:
        flash("Pertanyaan dan jawaban wajib diisi.","danger")
    else:
        c=db();c.execute("UPDATE faqs SET pertanyaan=?,jawaban=?,kategori=? WHERE id=?",(q,a,kat,fid));c.commit();c.close();audit("update","faqs",fid);flash("FAQ diperbarui.","success")
    return redirect(url_for("faq_admin"))
@app.post("/admin/faq/<int:fid>/delete")
@roles("owner")
def faq_delete(fid):
    c=db();c.execute("DELETE FROM faqs WHERE id=?",(fid,));c.commit();c.close();audit("delete","faqs",fid);flash("FAQ dihapus.","info");return redirect(url_for("faq_admin"))
@app.route("/admin/pelanggan")
@roles("admin","owner")
def customers():
    c=db();rows=c.execute("SELECT id,nama,email,no_hp,status,created_at FROM users WHERE role='user' ORDER BY id DESC").fetchall();c.close();return render_template("customers.html",users=rows)
@app.post("/admin/pelanggan/<int:uid>")
@roles("owner")
def customer_status(uid):
    c=db();c.execute("UPDATE users SET status=CASE WHEN status='aktif' THEN 'nonaktif' ELSE 'aktif' END WHERE id=? AND role='user'",(uid,));c.commit();c.close();audit("toggle_customer","users",uid);return redirect(url_for("customers"))
@app.route("/admin/transaksi",methods=["GET","POST"])
@roles("admin","owner")
def manual_transaction():
    c=db()
    if request.method=="POST":
        try:
            service_id=int(request.form["service"])
            vehicle_id=int(request.form["vehicle"])
            total=parse_rupiah(request.form.get("total"))
            tanggal=request.form["tanggal"].strip()
            date.fromisoformat(tanggal)
            if total<0:
                raise ValueError("Nominal transaksi tidak boleh negatif.")
            if not c.execute("SELECT 1 FROM services WHERE id=?",(service_id,)).fetchone() or not c.execute("SELECT 1 FROM vehicles WHERE id=?",(vehicle_id,)).fetchone():
                raise ValueError("Layanan atau kendaraan tidak ditemukan.")
            c.execute("INSERT INTO transactions(service_id,vehicle_id,total,tanggal,created_by) VALUES(?,?,?,?,?)",(service_id,vehicle_id,total,tanggal,current_user()["id"]))
            tid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
            c.commit();audit("create","transactions",tid);flash("Transaksi tersimpan.","success")
        except (ValueError,KeyError,TypeError,sqlite3.IntegrityError):
            flash("Periksa input transaksi. Pastikan nominal >= 0 dan tanggal valid.","danger")
        c.close();return redirect(url_for("manual_transaction"))
    ss=c.execute("SELECT id,nama FROM services WHERE status='aktif'").fetchall()
    vs=c.execute("SELECT * FROM vehicles WHERE status='aktif' ORDER BY jenis,merek,model").fetchall()
    rows=c.execute("""
        SELECT t.*,COALESCE(s.nama,'Layanan dihapus') layanan,
               COALESCE(u.nama,'Walk-in / Manual') pelanggan
        FROM transactions t
        LEFT JOIN services s ON s.id=t.service_id
        LEFT JOIN bookings b ON b.id=t.booking_id
        LEFT JOIN users u ON u.id=b.user_id
        ORDER BY t.id DESC LIMIT 50
    """).fetchall()
    c.close();return render_template("transactions.html",services=ss,vehicles=vs,rows=rows,today=date.today().isoformat())

@app.post("/admin/transaksi/<int:tid>/edit")
@roles("owner")
def transaction_edit(tid):
    try:
        total=parse_rupiah(request.form.get("total"))
        tanggal=request.form.get("tanggal","").strip()
        if total<0:
            raise ValueError("Nominal tidak boleh negatif.")
        c=db();trx=c.execute("SELECT id,tanggal FROM transactions WHERE id=?",(tid,)).fetchone()
        if not trx:
            c.close();return "Transaksi tidak ditemukan",404
        final_date=trx["tanggal"]
        if tanggal:
            date.fromisoformat(tanggal)
            final_date=tanggal
        c.execute("UPDATE transactions SET total=?,tanggal=? WHERE id=?",(total,final_date,tid))
        c.commit();c.close();audit("update","transactions",tid);flash("Nominal transaksi diperbarui.","success")
    except (ValueError,KeyError,TypeError):
        flash("Nominal atau tanggal transaksi tidak valid.","danger")
    return redirect(url_for("manual_transaction"))
@app.route("/admin/kendaraan",methods=["GET","POST"])
@roles("admin","owner")
def vehicle_admin():
    c=db()
    if request.method=="POST":
        jenis=request.form.get("jenis","Motor").strip()
        merek=request.form.get("merek","").strip()
        model=request.form.get("model","").strip()
        try:
            if jenis not in ("Motor","Mobil") or not merek or not model:
                raise ValueError("Jenis, merek, dan model kendaraan wajib diisi.")
            t_awal,t_akhir=parse_year_range(request.form.get("tahun_awal"),request.form.get("tahun_akhir"))
            st=initial_status()
            c.execute("INSERT INTO vehicles(jenis,merek,model,tahun_awal,tahun_akhir,status) VALUES(?,?,?,?,?,?)",(jenis,merek,model,t_awal,t_akhir,st))
            vid=c.execute("SELECT last_insert_rowid()").fetchone()[0]
            c.commit();audit("create","vehicles",vid);flash("Data kendaraan ditambahkan."+(PENDING_NOTE if st=="menunggu" else ""),"success")
        except ValueError as exc:
            flash(str(exc) or "Periksa rentang tahun kendaraan.","danger")
        c.close();return redirect(url_for("vehicle_admin"))
    rows=c.execute("SELECT * FROM vehicles ORDER BY jenis,merek,model").fetchall();c.close();return render_template("vehicles.html",vehicles=rows)
@app.post("/admin/kendaraan/<int:vid>/setujui")
@roles("owner")
def vehicle_approve(vid):
    c=db();c.execute("UPDATE vehicles SET status='aktif' WHERE id=?",(vid,));c.commit();c.close()
    audit("approve","vehicles",vid);flash("Kendaraan disetujui dan sudah bisa dipilih pelanggan.","success")
    return redirect(url_for("vehicle_admin"))
@app.post("/admin/faq/<int:fid>/setujui")
@roles("owner")
def faq_approve(fid):
    c=db();c.execute("UPDATE faqs SET status='aktif' WHERE id=?",(fid,));c.commit();c.close()
    audit("approve","faqs",fid);flash("FAQ disetujui dan sudah dipakai chatbot.","success")
    return redirect(url_for("faq_admin"))
@app.post("/admin/kendaraan/<int:vid>/edit")
@roles("owner")
def vehicle_edit(vid):
    jenis=request.form.get("jenis","Motor").strip()
    merek=request.form.get("merek","").strip()
    model=request.form.get("model","").strip()
    try:
        if jenis not in ("Motor","Mobil") or not merek or not model:
            raise ValueError("Jenis, merek, dan model kendaraan wajib diisi.")
        t_awal,t_akhir=parse_year_range(request.form.get("tahun_awal"),request.form.get("tahun_akhir"))
        c=db();c.execute("UPDATE vehicles SET jenis=?,merek=?,model=?,tahun_awal=?,tahun_akhir=? WHERE id=?",(jenis,merek,model,t_awal,t_akhir,vid));c.commit();c.close()
        audit("update","vehicles",vid);flash("Data kendaraan diperbarui.","success")
    except ValueError as exc:
        flash(str(exc) or "Periksa rentang tahun kendaraan.","danger")
    return redirect(url_for("vehicle_admin"))
@app.post("/admin/kendaraan/<int:vid>/delete")
@roles("owner")
def vehicle_delete(vid):
    c=db()
    used_booking=c.execute("SELECT 1 FROM bookings WHERE vehicle_id=? LIMIT 1",(vid,)).fetchone()
    used_trx=c.execute("SELECT 1 FROM transactions WHERE vehicle_id=? LIMIT 1",(vid,)).fetchone()
    if used_booking or used_trx:
        c.close();flash("Kendaraan tidak dapat dihapus karena sudah terhubung ke data booking atau transaksi.","warning")
        return redirect(url_for("vehicle_admin"))
    c.execute("DELETE FROM vehicles WHERE id=?",(vid,));c.commit();c.close()
    audit("delete","vehicles",vid);flash("Data kendaraan dihapus.","info")
    return redirect(url_for("vehicle_admin"))
@app.route("/admin/pengaturan",methods=["GET","POST"])
@roles("owner")
def settings_admin():
    c=db()
    if request.method=="POST":
        nama=request.form.get("nama_bengkel","").strip()
        kota=request.form.get("kota","").strip()
        alamat=request.form.get("alamat","").strip()
        whatsapp=request.form.get("whatsapp","").strip()
        jam_buka=request.form.get("jam_buka","").strip()
        maps_url=request.form.get("maps_url","").strip()
        ambang_raw=request.form.get("ambang_booking_padat","5").strip()
        try:
            if not nama or not alamat or not whatsapp:
                raise ValueError("Nama bengkel, alamat, dan nomor WhatsApp wajib diisi.")
            if maps_url and not maps_url.startswith(("http://","https://")):
                raise ValueError("Tautan Google Maps harus diawali http:// atau https://.")
            try:
                ambang=int(ambang_raw)
            except ValueError:
                raise ValueError("Ambang booking padat harus berupa angka.")
            if ambang<1:
                raise ValueError("Ambang booking padat minimal 1.")
            updates={
                "nama_bengkel":nama,
                "kota":kota or DEFAULT_SETTINGS["kota"],
                "alamat":alamat,
                "whatsapp":whatsapp,
                "jam_buka":jam_buka or DEFAULT_SETTINGS["jam_buka"],
                "maps_url":maps_url or DEFAULT_SETTINGS["maps_url"],
                "ambang_booking_padat":str(ambang),
            }
            for k,v in updates.items():
                c.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)",(k,v))
            c.commit();audit("update","settings",None);flash("Pengaturan bengkel diperbarui.","success")
        except ValueError as exc:
            flash(str(exc) or "Periksa kembali input pengaturan bengkel.","danger")
        c.close();return redirect(url_for("settings_admin"))
    current=get_settings(c);c.close()
    return render_template("settings_admin.html",s=current)

# =========================================================================
# Produk & paket (katalog barang dari dataset Excel, bisa diubah admin)
# =========================================================================
KENDARAAN_OPTIONS=["Motor","Mobil","Motor & Mobil"]

def _slug(text):
    return re.sub(r"[^a-z0-9]+","-",str(text or "").lower()).strip("-")

@app.template_global()
def produk_img(item,paket=False):
    """URL foto produk/paket; bila belum ada foto, pakai ilustrasi kategori."""
    photo=item["photo"] if "photo" in item.keys() else ""
    if photo:
        return url_for("static",filename=photo)
    kode=(item["kode"] if "kode" in item.keys() else "") or ""
    khusus=f"img/produk/item/{kode.upper()}.jpg"
    if kode and os.path.exists(os.path.join(BASE_DIR,"static",khusus)):
        return url_for("static",filename=khusus)  # ilustrasi khusus produk (buat_ilustrasi_produk.py)
    kategori=f"Paket {item['lini']}" if paket else item["kategori"]
    path=f"img/produk/{_slug(kategori)}.svg"
    if not os.path.exists(os.path.join(BASE_DIR,"static",path)):
        path="img/produk/headlamp-projie.svg"
    return url_for("static",filename=path)

# Ilustrasi khusus untuk jasa yang jenis pekerjaannya lebih spesifik dari kategori produknya.
SERVICE_ILLUSTRATION={"SRV-004":"lampu-tembak-touring","SRV-006":"lampu-variasi-drl","SRV-008":"headlamp-projie",
    "SRV-009":"headlamp-projie","SRV-SKT-01":"skotlet-lampu-mika","SRV-SKT-02":"skotlet-carbon-kevlar",
    "SRV-SKT-03":"skotlet-polos-glossy-doff","SRV-SKT-04":"skotlet-polos-glossy-doff","SRV-SKT-05":"skotlet-lembayung-bunglon",
    "SRV-SKT-06":"skotlet-carbon-kevlar","SRV-SKT-07":"skotlet-chrome-metalik"}

@app.template_global()
def service_img(service):
    """Gambar kartu jasa: foto jasa sendiri -> foto produk yang memakai jasa ini -> ilustrasi."""
    photo=service["photo"] if "photo" in service.keys() else ""
    if photo:
        return url_for("static",filename=photo)
    if not hasattr(g,"_jasa_photos"):
        c=db()
        rows=c.execute("SELECT kode_jasa,photo FROM products WHERE status='aktif' AND photo!='' ORDER BY harga_jual DESC").fetchall()
        rows+=c.execute("SELECT kode_jasa,photo FROM packages WHERE status='aktif' AND photo!=''").fetchall()
        # Kategori produk terbanyak per jasa -> dipakai untuk memilih ilustrasi yang sesuai.
        kat=c.execute("SELECT kode_jasa,kategori,COUNT(*) n FROM products WHERE status='aktif' GROUP BY kode_jasa,kategori ORDER BY n DESC").fetchall()
        c.close();g._jasa_photos={};g._jasa_kategori={}
        for r in rows:
            g._jasa_photos.setdefault(r["kode_jasa"],r["photo"])
        for r in kat:
            g._jasa_kategori.setdefault(r["kode_jasa"],r["kategori"])
    kode=service["kode"] if "kode" in service.keys() else None
    if kode and kode in g._jasa_photos:
        return url_for("static",filename=g._jasa_photos[kode])
    if kode and (kode in SERVICE_ILLUSTRATION or kode in g._jasa_kategori):
        slug=SERVICE_ILLUSTRATION.get(kode) or _slug(g._jasa_kategori[kode])
        if os.path.exists(os.path.join(BASE_DIR,"static","img","produk",slug+".svg")):
            return url_for("static",filename=f"img/produk/{slug}.svg")
    kategori=(service["kategori"] if "kategori" in service.keys() else "") or ""
    nama=(service["nama"] or "").lower()
    if "skotlet" in kategori.lower() or "wrapping" in nama or "skotlet" in nama:
        return url_for("static",filename="img/produk/skotlet-polos-glossy-doff.svg")
    return url_for("static",filename="img/produk/headlamp-projie.svg")

@app.template_global()
def wa_order_link(nama,kode):
    from urllib.parse import quote
    site=get_settings_cached()
    return f"https://wa.me/{site['whatsapp_wa']}?text="+quote(f"Halo {site['nama_bengkel']}, saya ingin pesan {nama} (kode {kode}). Apakah tersedia?")

def refresh_ml_catalog():
    try:
        get_ml(DB).refresh_catalog(DB)
    except Exception:
        app.logger.exception("Gagal memperbarui katalog ML")

def _service_ids_by_kode(c):
    return {r["kode"]:r["id"] for r in c.execute("SELECT id,kode FROM services WHERE status='aktif' AND kode IS NOT NULL").fetchall()}

@app.route("/produk")
def products_page():
    jenis=request.args.get("jenis","produk")
    lini=request.args.get("lini","");kategori=request.args.get("kategori","");kendaraan=request.args.get("kendaraan","")
    cari=request.args.get("q","").strip()[:80];urut=request.args.get("urut","")
    c=db()
    if jenis=="paket":
        sql="SELECT * FROM packages WHERE status='aktif'";args=[]
        if lini in ("Lampu","Skotlet"):sql+=" AND lini=?";args.append(lini)
        if kendaraan in ("Motor","Mobil"):sql+=f" AND {kendaraan.lower()}=1"
        if cari:sql+=" AND (nama LIKE ? OR rincian LIKE ?)";args+=[f"%{cari}%"]*2
        sql+=" ORDER BY harga_paket "+("DESC" if urut=="mahal" else "ASC")
    else:
        sql="SELECT * FROM products WHERE status='aktif'";args=[]
        if lini in ("Lampu","Skotlet"):sql+=" AND lini=?";args.append(lini)
        if kategori:sql+=" AND kategori=?";args.append(kategori)
        if kendaraan in ("Motor","Mobil"):sql+=f" AND {kendaraan.lower()}=1"
        if cari:sql+=" AND (nama LIKE ? OR spesifikasi LIKE ? OR peruntukan LIKE ? OR kategori LIKE ?)";args+=[f"%{cari}%"]*4
        sql+={"murah":" ORDER BY harga_jual+jasa ASC","mahal":" ORDER BY harga_jual+jasa DESC"}.get(urut," ORDER BY lini,kategori,harga_jual")
    rows=c.execute(sql,args).fetchall()
    kategori_list=c.execute("SELECT lini,kategori,COUNT(*) n FROM products WHERE status='aktif' GROUP BY lini,kategori ORDER BY lini,kategori").fetchall()
    jumlah={"produk":c.execute("SELECT COUNT(*) FROM products WHERE status='aktif'").fetchone()[0],
            "paket":c.execute("SELECT COUNT(*) FROM packages WHERE status='aktif'").fetchone()[0]}
    service_ids=_service_ids_by_kode(c);c.close()
    return render_template("products.html",rows=rows,jenis=jenis,lini=lini,kategori=kategori,kendaraan=kendaraan,cari=cari,urut=urut,
        kategori_list=kategori_list,jumlah=jumlah,service_ids=service_ids)

def _parse_product_form(form,is_new=False):
    data={}
    if is_new:
        kode=form.get("kode","").strip().upper()
        if not re.fullmatch(r"[A-Z0-9-]{3,30}",kode):
            raise ValueError("Kode produk wajib diisi (huruf besar, angka, dan tanda -), misalnya SKU-LED-010.")
        data["kode"]=kode
        data["lini"]="Skotlet" if form.get("lini")=="Skotlet" else "Lampu"
    for key in ("kategori","nama"):
        data[key]=form.get(key,"").strip()
        if not data[key]:
            raise ValueError("Kategori dan nama produk wajib diisi.")
    for key in ("spesifikasi","peruntukan","waktu","kode_jasa"):
        data[key]=form.get(key,"").strip()
    kend=form.get("kendaraan","Motor & Mobil")
    data["kendaraan"]=kend if kend in KENDARAAN_OPTIONS else "Motor & Mobil"
    data["motor"]=int("Motor" in data["kendaraan"]);data["mobil"]=int("Mobil" in data["kendaraan"])
    try:
        data["harga_jual"]=parse_rupiah(form.get("harga_jual"))
        data["jasa"]=parse_rupiah(form.get("jasa") or "0")
        data["harga_modal"]=parse_rupiah(form.get("harga_modal") or "0")
    except ValueError:
        raise ValueError("Harga jual, modal, dan jasa pasang harus berupa angka, misalnya 150000 atau 150.000.")
    try:
        data["stok"]=int(form.get("stok") or 0)
        if data["stok"]<0:raise ValueError
    except ValueError:
        raise ValueError("Stok harus berupa angka 0 atau lebih.")
    return data

@app.route("/admin/produk",methods=["GET","POST"])
@roles("admin","owner")
def manage_products():
    c=db()
    if request.method=="POST":
        try:
            data=_parse_product_form(request.form,is_new=True)
            if c.execute("SELECT 1 FROM products WHERE kode=?",(data["kode"],)).fetchone():
                raise ValueError(f"Kode {data['kode']} sudah dipakai produk lain.")
            data["photo"]=save_uploaded_image(request.files.get("photo"),"produk") or ""
            data["status"]=initial_status()
            cols=",".join(data);c.execute(f"INSERT INTO products({cols}) VALUES({','.join('?'*len(data))})",tuple(data.values()))
            pid=c.execute("SELECT last_insert_rowid()").fetchone()[0];c.commit();audit("create","products",pid)
            refresh_ml_catalog();flash(f"Produk {data['nama']} ditambahkan."+(PENDING_NOTE if data["status"]=="menunggu" else ""),"success")
        except ValueError as exc:
            flash(str(exc),"danger")
        c.close();return redirect(url_for("manage_products"))
    cari=request.args.get("q","").strip();lini=request.args.get("lini","")
    sql="SELECT * FROM products WHERE 1=1";args=[]
    if lini in ("Lampu","Skotlet"):sql+=" AND lini=?";args.append(lini)
    if cari:sql+=" AND (nama LIKE ? OR kode LIKE ? OR kategori LIKE ?)";args+=[f"%{cari}%"]*3
    products=c.execute(sql+" ORDER BY lini,kategori,nama",args).fetchall()
    packages=c.execute("SELECT * FROM packages ORDER BY lini,harga_paket").fetchall()
    kategori=[r[0] for r in c.execute("SELECT DISTINCT kategori FROM products ORDER BY kategori").fetchall()]
    jasa=c.execute("SELECT kode,nama FROM services WHERE kode IS NOT NULL ORDER BY kode").fetchall()
    tanpa_foto=c.execute("SELECT COUNT(*) FROM products WHERE photo='' OR photo IS NULL").fetchone()[0]
    c.close()
    return render_template("manage_products.html",products=products,packages=packages,kategori=kategori,jasa=jasa,
        cari=cari,lini=lini,tanpa_foto=tanpa_foto,kendaraan_options=KENDARAAN_OPTIONS)

def _update_photo(c,table,item_id,current):
    photo=current or ""
    if request.form.get("remove_photo")=="1":
        delete_uploaded_image(photo);photo=""
    new_photo=save_uploaded_image(request.files.get("photo"),"produk")
    if new_photo:
        delete_uploaded_image(photo);photo=new_photo
    c.execute(f"UPDATE {table} SET photo=? WHERE id=?",(photo,item_id))

@app.post("/admin/produk/<int:pid>/edit")
@roles("owner")
def product_edit(pid):
    c=db();item=c.execute("SELECT * FROM products WHERE id=?",(pid,)).fetchone()
    if not item:c.close();return render_template("404.html"),404
    try:
        data=_parse_product_form(request.form)
        c.execute(f"UPDATE products SET {','.join(k+'=?' for k in data)} WHERE id=?",(*data.values(),pid))
        _update_photo(c,"products",pid,item["photo"])
        c.commit();audit("update","products",pid);refresh_ml_catalog();flash(f"Produk {data['nama']} diperbarui.","success")
    except ValueError as exc:
        flash(str(exc),"danger")
    c.close();return redirect(url_for("manage_products",q=request.args.get("q",""),lini=request.args.get("lini",""))+f"#produk-{pid}")

@app.post("/admin/produk/<int:pid>/status")
@roles("owner")
def product_status(pid):
    c=db();c.execute("UPDATE products SET status=CASE WHEN status='aktif' THEN 'nonaktif' ELSE 'aktif' END WHERE id=?",(pid,));c.commit();c.close()
    audit("toggle_status","products",pid);refresh_ml_catalog();flash("Status produk diperbarui.","success")
    return redirect(url_for("manage_products")+f"#produk-{pid}")

@app.post("/admin/paket/<int:kid>/edit")
@roles("owner")
def package_edit(kid):
    c=db();item=c.execute("SELECT * FROM packages WHERE id=?",(kid,)).fetchone()
    if not item:c.close();return render_template("404.html"),404
    try:
        nama=request.form.get("nama","").strip()
        if not nama:raise ValueError("Nama paket wajib diisi.")
        try:
            normal=parse_rupiah(request.form.get("harga_normal"));harga=parse_rupiah(request.form.get("harga_paket"))
        except ValueError:
            raise ValueError("Harga paket harus berupa angka, misalnya 175000 atau 175.000.")
        c.execute("UPDATE packages SET nama=?,rincian=?,waktu=?,harga_normal=?,harga_paket=? WHERE id=?",
            (nama,request.form.get("rincian","").strip(),request.form.get("waktu","").strip(),normal,harga,kid))
        _update_photo(c,"packages",kid,item["photo"])
        c.commit();audit("update","packages",kid);refresh_ml_catalog();flash(f"Paket {nama} diperbarui.","success")
    except ValueError as exc:
        flash(str(exc),"danger")
    c.close();return redirect(url_for("manage_products")+f"#paket-{kid}")

@app.post("/admin/paket/<int:kid>/status")
@roles("owner")
def package_status(kid):
    c=db();c.execute("UPDATE packages SET status=CASE WHEN status='aktif' THEN 'nonaktif' ELSE 'aktif' END WHERE id=?",(kid,));c.commit();c.close()
    audit("toggle_status","packages",kid);refresh_ml_catalog();flash("Status paket diperbarui.","success")
    return redirect(url_for("manage_products")+f"#paket-{kid}")

# ---------- Foto cepat: tempel / seret / link gambar langsung dari browser ----------
FOTO_MAX_BYTES=5*1024*1024
FOTO_MAX_SIDE=1200

def _is_public_host(host):
    """Tolak alamat lokal/privat agar fitur 'ambil dari link' tidak bisa dipakai menembak jaringan internal."""
    import ipaddress,socket
    try:
        infos=socket.getaddrinfo(host,None)
    except (socket.gaierror,UnicodeError):
        return False
    for info in infos:
        ip=ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return bool(infos)

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):
        return None

def fetch_image_bytes(url):
    """Ambil gambar dari link http(s) atau data:image (hasil 'Salin alamat gambar' di Google Gambar)."""
    import base64
    from urllib.parse import urlparse,urljoin
    url=(url or "").strip()
    if url.startswith("data:image/"):
        try:
            head,data=url.split(",",1)
            raw=base64.b64decode(data) if ";base64" in head else urllib.request.unquote_to_bytes(data)
        except Exception:
            raise ValueError("Link data gambar tidak valid.")
        if len(raw)>FOTO_MAX_BYTES:raise ValueError("Gambar lebih dari 5 MB.")
        return raw
    opener=urllib.request.build_opener(_NoRedirect)
    for _ in range(4):  # ikuti maksimal 3 pengalihan, tiap tujuan dicek ulang
        parts=urlparse(url)
        if parts.scheme not in ("http","https") or not parts.hostname:
            raise ValueError("Link harus diawali http:// atau https://")
        if not _is_public_host(parts.hostname):
            raise ValueError("Link mengarah ke alamat yang tidak diizinkan.")
        req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36","Accept":"image/*"})
        try:
            resp=opener.open(req,timeout=12)
        except urllib.error.HTTPError as exc:
            if exc.code in (301,302,303,307,308) and exc.headers.get("Location"):
                url=urljoin(url,exc.headers["Location"]);continue
            raise ValueError(f"Situs menolak permintaan (kode {exc.code}). Coba klik kanan → Salin gambar lalu tempel (Ctrl+V).")
        except (urllib.error.URLError,TimeoutError,OSError):
            raise ValueError("Gagal mengambil gambar dari link (situs tidak bisa dihubungi).")
        with resp:
            raw=resp.read(FOTO_MAX_BYTES+1)
        if len(raw)>FOTO_MAX_BYTES:raise ValueError("Gambar lebih dari 5 MB.")
        return raw
    raise ValueError("Terlalu banyak pengalihan pada link gambar.")

def save_image_bytes(raw,subfolder="produk"):
    """Validasi isi file benar-benar gambar, perkecil ke maks 1200px, simpan sebagai JPG."""
    from io import BytesIO
    from PIL import Image,UnidentifiedImageError
    try:
        img=Image.open(BytesIO(raw));img.load()
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise ValueError("File/link tersebut bukan gambar yang bisa dibaca (JPG, PNG, WEBP, GIF).")
    if getattr(img,"is_animated",False):img.seek(0)
    if img.mode in ("RGBA","LA","P"):
        img=img.convert("RGBA");bg=Image.new("RGB",img.size,(255,255,255));bg.paste(img,mask=img.split()[-1]);img=bg
    else:
        img=img.convert("RGB")
    if min(img.size)<120:raise ValueError("Gambar terlalu kecil (minimal 120 px). Buka gambar ukuran penuh lalu salin lagi.")
    img.thumbnail((FOTO_MAX_SIDE,FOTO_MAX_SIDE))
    target_dir=os.path.join(UPLOAD_ROOT,subfolder);os.makedirs(target_dir,exist_ok=True)
    filename=f"{uuid.uuid4().hex}.jpg"
    img.save(os.path.join(target_dir,filename),"JPEG",quality=85,optimize=True)
    return f"uploads/{subfolder}/{filename}"

@app.get("/admin/produk/foto")
@roles("admin","owner")
def photo_quick():
    tampil=request.args.get("tampil","kosong")
    c=db()
    where="" if tampil=="semua" else " WHERE photo='' OR photo IS NULL"
    products=c.execute("SELECT id,kode,nama,kategori,lini,photo,spesifikasi FROM products"+where+" ORDER BY lini,kategori,nama").fetchall()
    packages=c.execute("SELECT id,kode,nama,lini,photo,rincian FROM packages"+where+" ORDER BY lini,harga_paket").fetchall()
    total=c.execute("SELECT (SELECT COUNT(*) FROM products)+(SELECT COUNT(*) FROM packages)").fetchone()[0]
    sisa=c.execute("SELECT (SELECT COUNT(*) FROM products WHERE photo='' OR photo IS NULL)+(SELECT COUNT(*) FROM packages WHERE photo='' OR photo IS NULL)").fetchone()[0]
    c.close()
    return render_template("photo_quick.html",products=products,packages=packages,tampil=tampil,total=total,sisa=sisa)

@app.post("/admin/produk/foto/<jenis>/<int:item_id>")
@roles("admin","owner")
def photo_quick_save(jenis,item_id):
    table={"produk":"products","paket":"packages"}.get(jenis)
    if not table:return jsonify({"error":"Jenis tidak dikenal."}),404
    c=db();item=c.execute(f"SELECT id,photo FROM {table} WHERE id=?",(item_id,)).fetchone()
    if not item:c.close();return jsonify({"error":"Produk tidak ditemukan."}),404
    if not is_owner() and (request.form.get("hapus")=="1" or item["photo"]):
        c.close();return jsonify({"error":"Foto yang sudah ada hanya dapat diganti atau dihapus oleh owner."}),403
    try:
        if request.form.get("hapus")=="1":
            delete_uploaded_image(item["photo"]);c.execute(f"UPDATE {table} SET photo='' WHERE id=?",(item_id,));c.commit()
            row=c.execute(f"SELECT * FROM {table} WHERE id=?",(item_id,)).fetchone();c.close()
            refresh_ml_catalog();return jsonify({"ok":True,"src":produk_img(row,table=="packages"),"hapus":True})
        f=request.files.get("photo")
        raw=f.read(FOTO_MAX_BYTES+1) if f and f.filename else fetch_image_bytes(request.form.get("url"))
        if not raw:raise ValueError("Tempel gambar atau link gambar terlebih dahulu.")
        if len(raw)>FOTO_MAX_BYTES:raise ValueError("Gambar lebih dari 5 MB.")
        new_photo=save_image_bytes(raw)
    except ValueError as exc:
        c.close();return jsonify({"error":str(exc)}),400
    delete_uploaded_image(item["photo"])
    c.execute(f"UPDATE {table} SET photo=? WHERE id=?",(new_photo,item_id));c.commit();c.close()
    audit("photo",table,item_id);refresh_ml_catalog()
    return jsonify({"ok":True,"src":url_for("static",filename=new_photo)})

@app.errorhandler(413)
def file_too_large(e):
    flash("Ukuran file melebihi batas maksimal 5 MB.","danger")
    return redirect(request.referrer or url_for("dashboard"))
@app.errorhandler(404)
def not_found(e):return render_template("404.html"),404
if __name__=="__main__":app.run(host="0.0.0.0",port=5000,debug=False)
