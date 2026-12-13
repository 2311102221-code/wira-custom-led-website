"""Pipeline pelatihan & evaluasi seluruh model ML Wira Custom.

Jalankan:  python -m ml.train
Hasil   :  models/intent_model.joblib, models/forecast_model.joblib,
           models/metrics.json, models/forecast.json
"""
import json
import os
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from . import chatbot, forecast, recommender
from .catalog import BASE_DIR, DATASET_DIR, build_items
from .synthetic import GENERATED_DIR, write_all

MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "wira.db")
TEST_WEEKS = 26
HORIZON = 8
REAL_WEIGHT = 3   # pertanyaan riil berlabel owner diulang 3x agar lebih berpengaruh dari data simulasi


def _gen(name):
    return os.path.join(GENERATED_DIR, name)


def ensure_generated():
    needed = ["chatbot_intents.csv", "chatbot_test_manual.csv", "rekomendasi_uji.csv", "booking_history.csv"]
    if not all(os.path.exists(_gen(n)) for n in needed):
        write_all()


# ---------------------------------------------------------------------- #
def real_chat_labels(db_path):
    """Pertanyaan pelanggan riil dari chat_logs yang sudah diberi label intent oleh owner."""
    try:
        c = sqlite3.connect(db_path)
        df = pd.read_sql_query("SELECT id, pertanyaan AS text, label AS intent FROM chat_logs "
                               "WHERE label IS NOT NULL AND label != '' AND label != 'abaikan'", c)
        c.close()
    except Exception:
        return pd.DataFrame(columns=["text", "intent", "template_id"])
    df["template_id"] = "riil-" + df["id"].astype(str)
    return df[["text", "intent", "template_id"]]


def train_intent(log=print, db_path=DB_PATH):
    train = pd.read_csv(_gen("chatbot_intents.csv"))
    real = real_chat_labels(db_path)
    real = real[real["intent"].isin(set(train["intent"]))]
    n_real = int(len(real))
    if n_real:
        train = pd.concat([train] + [real] * REAL_WEIGHT, ignore_index=True)
    log(f"  [chatbot] pertanyaan riil berlabel dipakai: {n_real}")
    test = pd.read_csv(_gen("chatbot_test_manual.csv"))
    # GroupKFold per template: kalimat dari template yang sama tidak boleh muncul di
    # data latih dan validasi sekaligus -> mengukur generalisasi ke pola kalimat baru.
    cv = {}
    for name, model in chatbot.candidate_models().items():
        f1s = []
        for tr, va in GroupKFold(n_splits=5).split(train["text"], train["intent"], train["template_id"]):
            model.fit(train["text"].iloc[tr], train["intent"].iloc[tr])
            f1s.append(f1_score(train["intent"].iloc[va], model.predict(train["text"].iloc[va]), average="macro"))
        cv[name] = round(float(np.mean(f1s)), 4)
        log(f"  [chatbot] CV macro-F1 {name}: {cv[name]}")
    best = max(cv, key=cv.get)
    model = chatbot.candidate_models()[best].fit(train["text"], train["intent"])

    proba = model.predict_proba(test["text"])
    pred = model.classes_[proba.argmax(1)]
    conf = proba.max(1)
    labels = sorted(train["intent"].unique())
    confident = conf >= chatbot.CONFIDENCE_THRESHOLD
    metrics = {
        "model_terpilih": best,
        "cv_macro_f1": cv,
        "jumlah_data_latih": int(len(train)),
        "jumlah_pertanyaan_riil": n_real,
        "jumlah_data_uji_manual": int(len(test)),
        "jumlah_intent": len(labels),
        "akurasi_uji": round(float(accuracy_score(test["intent"], pred)), 4),
        "macro_f1_uji": round(float(f1_score(test["intent"], pred, average="macro")), 4),
        "ambang_keyakinan": chatbot.CONFIDENCE_THRESHOLD,
        "cakupan_di_atas_ambang": round(float(confident.mean()), 4),
        "akurasi_di_atas_ambang": round(float((pred[confident] == test["intent"][confident]).mean()), 4),
        "per_intent": {k: {m: round(v[m], 3) for m in ("precision", "recall", "f1-score")}
                       for k, v in classification_report(test["intent"], pred, output_dict=True,
                                                         zero_division=0).items() if k in labels},
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(test["intent"], pred, labels=labels).tolist()},
        "salah_prediksi": [{"text": t, "asli": a, "prediksi": p, "keyakinan": round(float(c), 3)}
                           for t, a, p, c in zip(test["text"], test["intent"], pred, conf) if a != p],
    }
    log(f"  [chatbot] terpilih {best}; uji manual akurasi={metrics['akurasi_uji']} macro-F1={metrics['macro_f1_uji']}")
    return model, metrics


def eval_recommender(log=print):
    items = build_items()
    uji = pd.read_csv(_gen("rekomendasi_uji.csv"))
    variants = {
        "Acak (hanya filter, tanpa ML)": recommender.evaluate_random_baseline(items, uji),
        "TF-IDF kata": recommender.evaluate(recommender.Recommender(items, use_expansion=False, use_char=False), uji),
        "TF-IDF kata + karakter": recommender.evaluate(recommender.Recommender(items, use_expansion=False), uji),
        "TF-IDF kata + karakter + ekspansi sinonim": recommender.evaluate(recommender.Recommender(items), uji),
    }
    for k, v in variants.items():
        log(f"  [rekomendasi] {k}: P@5={v['precision']} R@5={v['recall']} NDCG@5={v['ndcg']}")
    return {"k": 5, "jumlah_item": int(len(items)), "jumlah_skenario_uji": int(len(uji)),
            "model_aktif": "TF-IDF kata + karakter + ekspansi sinonim", "varian": variants}


def train_forecast(db_path=DB_PATH, log=print):
    series = forecast.weekly_series(_gen("booking_history.csv"), db_path)
    df = forecast.make_features(series)
    train, test = df.iloc[:-TEST_WEEKS], df.iloc[-TEST_WEEKS:]
    best, cv = forecast.select_model(train)
    log(f"  [prediksi] CV MAE: {cv} -> terpilih {best}")

    model = forecast.candidate_models()[best].fit(train[forecast.FEATURES], train["target"])
    test_pred = model.predict(test[forecast.FEATURES])
    comparison = {f"{best} (model)": forecast.regression_metrics(test["target"], test_pred)}
    for name, pred in forecast.baseline_predictions(test).items():
        comparison[name] = forecast.regression_metrics(test["target"], pred)
    resid_std = float(np.std(test["target"] - test_pred))

    final = forecast.candidate_models()[best].fit(df[forecast.FEATURES], df["target"])
    future = forecast.recursive_forecast(final, series, HORIZON)
    for i, f in enumerate(future, start=1):
        # Interval ~80%: residual uji, melebar seiring horizon karena galat rekursif menumpuk.
        width = 1.28 * resid_std * np.sqrt(1 + 0.15 * (i - 1))
        f["batas_bawah"] = round(max(0.0, f["prediksi"] - width), 1)
        f["batas_atas"] = round(f["prediksi"] + width, 1)

    importance = {}
    est = final.steps[-1][1] if hasattr(final, "steps") else final
    if hasattr(est, "feature_importances_"):
        importance = dict(sorted(((k, round(float(v), 4)) for k, v in zip(forecast.FEATURES,
                                                                            est.feature_importances_)),
                                 key=lambda kv: -kv[1]))
    elif hasattr(est, "coef_"):
        importance = dict(sorted(((k, round(float(v), 4)) for k, v in zip(forecast.FEATURES, est.coef_)),
                                 key=lambda kv: -abs(kv[1])))
    metrics = {
        "model_terpilih": best, "cv_mae": cv, "minggu_uji": TEST_WEEKS,
        "jumlah_minggu": int(len(series)), "minggu_data_aplikasi": int((series["sumber"] == "aplikasi").sum()),
        "data_riil_mulai": str(forecast.real_data_start(db_path) or ""),
        "periode": [str(series.index[0]), str(series.index[-1])],
        "perbandingan_uji": comparison, "std_residual": round(resid_std, 2), "pengaruh_fitur": importance,
    }
    log(f"  [prediksi] uji {TEST_WEEKS} minggu: {comparison}")
    payload = {
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "model": best,
        "riwayat": [{"minggu_akhir": str(w), "booking": int(v), "sumber": s}
                    for w, v, s in zip(series.index[-26:], series["booking"].iloc[-26:], series["sumber"].iloc[-26:])],
        "uji": [{"minggu_akhir": str(w), "aktual": int(a), "prediksi": round(float(p), 1)}
                for w, a, p in zip(test.index, test["target"], test_pred)],
        "prediksi": future,
    }
    return final, metrics, payload


# ---------------------------------------------------------------------- #
def train_all(db_path=DB_PATH, log=print):
    os.makedirs(MODELS_DIR, exist_ok=True)
    ensure_generated()
    log("Melatih model chatbot (klasifikasi intent)...")
    intent_model, intent_metrics = train_intent(log, db_path)
    log("Mengevaluasi sistem rekomendasi...")
    rec_metrics = eval_recommender(log)
    log("Melatih model prediksi booking mingguan...")
    fc_model, fc_metrics, fc_payload = train_forecast(db_path, log)

    joblib.dump(intent_model, os.path.join(MODELS_DIR, "intent_model.joblib"))
    joblib.dump(fc_model, os.path.join(MODELS_DIR, "forecast_model.joblib"))
    metrics = {
        "dilatih_pada": datetime.now().isoformat(timespec="seconds"),
        "catatan_data": ("Katalog produk/jasa/paket: data riil dari dataset Excel bengkel (dipakai langsung "
                         "oleh rekomendasi dan chatbot). Pertanyaan chatbot, skenario uji rekomendasi, dan riwayat "
                         "booking s.d. 2026-11-29: DATA SIMULASI (dataset/generated). Data riil aplikasi ikut "
                         "dilatih: pertanyaan pelanggan yang sudah diberi label owner (chatbot) serta booking + "
                         "transaksi walk-in sejak tanggal mulai data riil (prediksi)."),
        "chatbot": intent_metrics, "rekomendasi": rec_metrics, "prediksi_booking": fc_metrics,
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(MODELS_DIR, "forecast.json"), "w", encoding="utf-8") as fh:
        json.dump(fc_payload, fh, ensure_ascii=False, indent=2)
    log(f"Selesai. Model & metrik disimpan di {MODELS_DIR}")
    return metrics


if __name__ == "__main__":
    train_all()
