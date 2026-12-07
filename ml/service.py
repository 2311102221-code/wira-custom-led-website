"""Penghubung model ML dengan aplikasi Flask (dimuat sekali, dipakai ulang)."""
import json
import os
import threading

import joblib

from . import chatbot
from .catalog import items_from_frames, load_all, load_from_db
from .recommender import Recommender
from .train import DB_PATH, MODELS_DIR, train_all

_lock = threading.Lock()


class MLService:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.catalog = load_all()
        self.refresh_catalog()
        self._load_models()

    def refresh_catalog(self, db_path=None):
        """Bangun ulang rekomendasi & chatbot dari produk/paket aktif di database
        (harga, stok, status hasil edit admin). Jatuh ke data Excel bila DB belum berisi produk."""
        if db_path:
            self.db_path = db_path
        frames = load_from_db(self.db_path)
        if frames:
            products, packages = frames
            items = items_from_frames(products, packages)
        else:
            items, packages = self.catalog["items"], self.catalog["packages"]
        self.recommender = Recommender(items)
        self.responder = chatbot.Responder(self.recommender, self.catalog["services"], packages)

    def _load_models(self):
        intent_path = os.path.join(MODELS_DIR, "intent_model.joblib")
        if not os.path.exists(intent_path):
            train_all(log=lambda *_: None)
        try:
            self.intent_model = joblib.load(intent_path)
        except Exception:
            # File model dari versi scikit-learn lain/korup -> latih ulang di server ini.
            train_all(log=lambda *_: None)
            self.intent_model = joblib.load(intent_path)
        self.metrics = self._read_json("metrics.json")
        self.forecast = self._read_json("forecast.json")

    @staticmethod
    def _read_json(name):
        path = os.path.join(MODELS_DIR, name)
        if not os.path.exists(path):
            return {}
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------ #
    def classify(self, text):
        return chatbot.predict_intent(self.intent_model, text)

    def chat(self, text, site):
        """Kembalikan (jawaban|None, intent, keyakinan). None = keyakinan rendah."""
        intent, conf = self.classify(text)
        if conf < chatbot.CONFIDENCE_THRESHOLD:
            return None, intent, conf
        return self.responder.answer(intent, text, site), intent, conf

    def fallback(self, site):
        return self.responder.fallback(site)

    def recommend(self, query, kendaraan=None, budget=None, k=6):
        return self.recommender.recommend(query, kendaraan=kendaraan, budget=budget, k=k)

    def retrain(self, db_path):
        with _lock:
            metrics = train_all(db_path=db_path, log=lambda *_: None)
            self._load_models()
            return metrics


_instance = None


def get_ml(db_path=None):
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = MLService(db_path or DB_PATH)
    elif db_path and db_path != _instance.db_path:
        _instance.refresh_catalog(db_path)
    return _instance
