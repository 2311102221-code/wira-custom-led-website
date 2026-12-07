document.querySelectorAll('.table').forEach((table) => {
  if (table.querySelectorAll('tbody tr').length > 8) {
    table.classList.add('table-hover');
  }
});

const dashboard = document.querySelector('[data-booking-stats-url]');

if (dashboard) {
  const loadCard = dashboard.querySelector('.booking-load-card');
  const todayCount = dashboard.querySelector('[data-booking-today-count]');
  const totalCount = dashboard.querySelector('[data-booking-total]');
  const loadLabel = dashboard.querySelector('[data-booking-load-label]');
  const thresholdLabel = dashboard.querySelector('[data-booking-threshold]');

  const refreshBookingStats = async () => {
    try {
      const response = await fetch(dashboard.dataset.bookingStatsUrl, {
        headers: { Accept: 'application/json' },
        credentials: 'same-origin',
      });

      if (!response.ok) {
        throw new Error(`Booking stats request failed: HTTP ${response.status}`);
      }

      const stats = await response.json();
      const busy = stats.hari_ini >= stats.ambang_booking_padat;

      todayCount.textContent = stats.hari_ini;
      totalCount.textContent = stats.booking;
      thresholdLabel.textContent = stats.ambang_booking_padat;
      loadLabel.textContent = busy ? 'Ramai' : 'Aman';
      loadCard.classList.toggle('metric-booking-busy', busy);
      loadCard.classList.toggle('metric-booking-quiet', !busy);
    } catch (error) {
      console.error('Gagal memperbarui statistik booking:', error);
    }
  };

  refreshBookingStats();
  window.setInterval(() => {
    if (!document.hidden) {
      refreshBookingStats();
    }
  }, 30000);
}
// Grafik prediksi booking mingguan (dashboard owner & halaman model ML).
const forecastCanvas = document.getElementById('forecastChart');
const forecastDataEl = document.getElementById('forecastData');

if (forecastCanvas && forecastDataEl && window.Chart) {
  const data = JSON.parse(forecastDataEl.textContent);
  const fmt = (iso) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}`;
  const hist = data.riwayat || [];
  const pred = data.prediksi || [];
  const labels = [...hist.map((h) => fmt(h.minggu_akhir)), ...pred.map((p) => fmt(p.minggu_akhir))];
  const pad = (arr, before) => [...Array(before).fill(null), ...arr];
  const lastHist = hist.length ? hist[hist.length - 1].booking : null;
  // Garis prediksi disambung dari titik riwayat terakhir agar terlihat menyambung.
  const predLine = pad([lastHist, ...pred.map((p) => p.prediksi)], hist.length - 1);
  const lower = pad([lastHist, ...pred.map((p) => p.batas_bawah)], hist.length - 1);
  const upper = pad([lastHist, ...pred.map((p) => p.batas_atas)], hist.length - 1);

  new window.Chart(forecastCanvas, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Booking aktual', data: hist.map((h) => h.booking), borderColor: '#0b0f1a', backgroundColor: '#0b0f1a', tension: 0.3, pointRadius: 3 },
        { label: 'Batas atas', data: upper, borderColor: 'transparent', backgroundColor: 'rgba(30,107,255,.12)', pointRadius: 0, fill: '+1' },
        { label: 'Batas bawah', data: lower, borderColor: 'transparent', pointRadius: 0, fill: false },
        { label: 'Prediksi', data: predLine, borderColor: '#1e6bff', backgroundColor: '#1e6bff', borderDash: [6, 4], tension: 0.3, pointRadius: 3 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { filter: (item) => !item.text.startsWith('Batas'), boxWidth: 12 } },
        tooltip: { filter: (item) => item.raw !== null },
      },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: 'Booking / minggu' } },
        x: { title: { display: true, text: 'Minggu berakhir (tgl/bln)' } },
      },
    },
  });
}
