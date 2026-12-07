"""Prediksi jumlah booking per minggu (Senin–Minggu).

Fitur per minggu:
- lag 1–4 minggu & rata-rata bergerak 4/8 minggu  -> pola terkini.
- fitur kalender: minggu ke-n (sin/cos), bulan, jumlah hari gajian, hari
  persiapan mudik, hari libur Lebaran, hari libur akhir tahun, musim hujan.
  Fitur kalender diketahui di muka sehingga bisa dipakai untuk peramalan.
- indeks tren.

Model dibandingkan dengan baseline naif (minggu lalu), seasonal naive (minggu
yang sama tahun lalu), dan rata-rata 4 minggu. Peramalan beberapa minggu ke
depan dilakukan secara rekursif (prediksi dipakai sebagai lag berikutnya).
"""
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .synthetic import HISTORY_END, lebaran_phase

LAGS = (1, 2, 3, 4)
FEATURES = ["lag_1", "lag_2", "lag_3", "lag_4", "ma_4", "ma_8", "std_4", "woy_sin", "woy_cos", "bulan",
            "hari_gajian", "hari_mudik", "hari_libur_lebaran", "hari_akhir_tahun", "musim_hujan", "tren"]


def calendar_features(week_end):
    """Fitur kalender untuk minggu yang berakhir pada ``week_end`` (hari Minggu)."""
    days = [week_end - timedelta(days=i) for i in range(6, -1, -1)]
    woy = week_end.isocalendar()[1]
    phases = [lebaran_phase(d) for d in days]
    return {
        "woy_sin": np.sin(2 * np.pi * woy / 52.18), "woy_cos": np.cos(2 * np.pi * woy / 52.18),
        "bulan": week_end.month,
        "hari_gajian": sum(d.day >= 25 or d.day <= 3 for d in days),
        "hari_mudik": phases.count("mudik"),
        "hari_libur_lebaran": phases.count("libur"),
        "hari_akhir_tahun": sum(d.month == 12 and d.day >= 15 for d in days),
        "musim_hujan": int(week_end.month in (11, 12, 1, 2)),
    }


def weekly_series(history_csv, db_path=None, today=None):
    """Deret jumlah booking mingguan.

    - Sampai HISTORY_END: dari riwayat (simulasi) ``booking_history.csv``.
    - Setelah itu: dari tabel ``bookings`` aplikasi (status selain 'ditolak'),
      hanya minggu yang sudah lengkap, dan hanya bila aplikasi sudah punya data riil.
    """
    hist = pd.read_csv(history_csv, parse_dates=["tanggal"])
    s = hist.set_index("tanggal").resample("W-SUN").size().rename("booking")
    s.index = s.index.date
    source = pd.Series("simulasi", index=s.index)
    if db_path:
        today = today or date.today()
        last_complete = today - timedelta(days=today.weekday() + 1)
        try:
            c = sqlite3.connect(db_path)
            real = pd.read_sql_query("SELECT tanggal FROM bookings WHERE status!='ditolak'", c, parse_dates=["tanggal"])
            c.close()
        except Exception:
            real = pd.DataFrame(columns=["tanggal"])
        real = real[(real["tanggal"].dt.date > HISTORY_END) & (real["tanggal"].dt.date <= last_complete)]
        if len(real):
            idx = pd.date_range(HISTORY_END + timedelta(days=7), last_complete, freq="W-SUN")
            r = real.set_index("tanggal").resample("W-SUN").size().reindex(idx, fill_value=0)
            r.index = r.index.date
            s = pd.concat([s, r])
            source = pd.concat([source, pd.Series("aplikasi", index=r.index)])
    return pd.DataFrame({"booking": s.astype(float), "sumber": source})


def make_features(series):
    """DataFrame fitur + target dari deret mingguan (baris awal tanpa lag lengkap dibuang)."""
    y = series["booking"].to_numpy(dtype=float)
    weeks = list(series.index)
    rows = []
    for t in range(8, len(y)):
        f = {f"lag_{k}": y[t - k] for k in LAGS}
        f["ma_4"] = y[t - 4:t].mean()
        f["ma_8"] = y[t - 8:t].mean()
        f["std_4"] = y[t - 4:t].std()
        f.update(calendar_features(weeks[t]))
        f["tren"] = t
        f["target"] = y[t]
        f["minggu"] = weeks[t]
        f["lag_52"] = y[t - 52] if t >= 52 else np.nan
        rows.append(f)
    return pd.DataFrame(rows).set_index("minggu")


def candidate_models():
    return {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
        "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2,
                                                       subsample=0.8, random_state=42),
    }


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAPE": round(float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100), 2),
    }


def baseline_predictions(df):
    return {
        "Naive (minggu lalu)": df["lag_1"],
        "Seasonal naive (tahun lalu)": df["lag_52"].fillna(df["ma_4"]),
        "Rata-rata 4 minggu": df["ma_4"],
    }


def select_model(train_df, n_splits=4):
    """Pilih model terbaik dengan time-series cross-validation (MAE) pada data latih saja."""
    X, y = train_df[FEATURES], train_df["target"]
    scores = {}
    for name, model in candidate_models().items():
        maes = []
        for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
            model.fit(X.iloc[tr], y.iloc[tr])
            maes.append(mean_absolute_error(y.iloc[va], model.predict(X.iloc[va])))
        scores[name] = round(float(np.mean(maes)), 3)
    best = min(scores, key=scores.get)
    return best, scores


def recursive_forecast(model, series, horizon=8):
    """Ramal ``horizon`` minggu setelah minggu terakhir di ``series``."""
    y = list(series["booking"].astype(float))
    last = series.index[-1]
    out = []
    for h in range(1, horizon + 1):
        week_end = last + timedelta(days=7 * h)
        t = len(y)
        f = {f"lag_{k}": y[t - k] for k in LAGS}
        f["ma_4"] = float(np.mean(y[t - 4:t]))
        f["ma_8"] = float(np.mean(y[t - 8:t]))
        f["std_4"] = float(np.std(y[t - 4:t]))
        f.update(calendar_features(week_end))
        f["tren"] = t
        pred = max(0.0, float(model.predict(pd.DataFrame([f])[FEATURES])[0]))
        y.append(pred)
        out.append({"minggu_mulai": (week_end - timedelta(days=6)).isoformat(), "minggu_akhir": week_end.isoformat(),
                    "prediksi": round(pred, 1)})
    return out
