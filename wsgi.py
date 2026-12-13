"""Titik masuk WSGI untuk server produksi.

- Gunicorn (VPS):      gunicorn -w 2 -b 127.0.0.1:8000 wsgi:app
- cPanel/Passenger:    lihat passenger_wsgi.py
"""
from app import app

application = app  # nama yang dicari sebagian penyedia hosting

if __name__ == "__main__":
    app.run()
