"""Hafif (lightweight), kurulabilir Mobil PWA arayüzü, manifest, servis çalışanı ve SVG ikon.

Sıfır harici JS/CSS bağımlılığı; istemci tarafı 1600px JPEG küçültme ve isteğe bağlı dokunmatik saat kutusu seçimi.
Ham fotoğraflar ne sunucu diskinde ne de tarayıcı deposunda saklanır.
"""
from __future__ import annotations

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <rect width="128" height="128" rx="28" fill="#0f172a"/>
  <circle cx="64" cy="64" r="44" fill="none" stroke="#38bdf8" stroke-width="7"/>
  <line x1="64" y1="64" x2="64" y2="36" stroke="#f8fafc" stroke-width="6" stroke-linecap="round"/>
  <line x1="64" y1="64" x2="86" y2="74" stroke="#38bdf8" stroke-width="6" stroke-linecap="round"/>
  <circle cx="64" cy="64" r="5" fill="#f8fafc"/>
</svg>"""

MANIFEST_JSON = {
    "name": "Saat Çizimi Karar Destek",
    "short_name": "CDT Destek",
    "description": "Saat Çizimi Testi için hafif mobil karar destek arayüzü (tanı koymaz).",
    "start_url": "/mobile",
    "scope": "/",
    "display": "standalone",
    "background_color": "#0f172a",
    "theme_color": "#0f172a",
    "id": "/mobile",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"},
    ],
}


def icon_png(size: int) -> bytes:
    """Kurulabilirlik için PNG simge (Chrome 192/512 piksel ister); ICON_SVG ile aynı çizim."""
    import cv2
    import numpy as np
    k = size / 128.0
    img = np.full((size, size, 3), (0x2a, 0x17, 0x0f), np.uint8)  # BGR #0f172a
    c = (int(64 * k), int(64 * k))
    sky, white = (0xf8, 0xbd, 0x38), (0xfc, 0xfa, 0xf8)
    cv2.circle(img, c, int(44 * k), sky, max(2, int(7 * k)), cv2.LINE_AA)
    cv2.line(img, c, (int(64 * k), int(36 * k)), white, max(2, int(6 * k)), cv2.LINE_AA)
    cv2.line(img, c, (int(86 * k), int(74 * k)), sky, max(2, int(6 * k)), cv2.LINE_AA)
    cv2.circle(img, c, max(2, int(5 * k)), white, -1, cv2.LINE_AA)
    return cv2.imencode(".png", img)[1].tobytes()

SW_JS = """const CACHE = 'cdt-pwa-v2';
const SHELL = ['/mobile', '/manifest.webmanifest', '/icon.svg'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (url.pathname.startsWith('/api/') || e.request.method !== 'GET') return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
"""

MOBILE_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#0f172a">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<title>Saat Çizimi Analizi — Mobil Karar Destek</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --line:#334155; --text:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
  * { box-sizing:border-box; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:14px 14px 32px; -webkit-tap-highlight-color:transparent; }
  .wrap { max-width:520px; margin:0 auto; }
  header { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; }
  h1 { font-size:1.15rem; margin:0; }
  .pill { font-size:0.75rem; padding:4px 9px; border-radius:999px; background:#1e293b; border:1px solid var(--line); color:var(--muted); white-space:nowrap; }
  .pill.on { border-color:#15803d; color:#86efac; }
  .card { background:var(--card); border-radius:14px; padding:14px; margin-bottom:12px; border:1px solid rgba(148,163,184,0.12); }
  .warn { border-left:4px solid var(--warn); font-size:0.82rem; color:#fde68a; line-height:1.4; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .btn { display:block; width:100%; text-align:center; background:var(--accent); color:#082f49; font-weight:700; font-size:0.95rem; padding:13px 10px; border-radius:11px; border:0; cursor:pointer; }
  .btn.sec { background:#334155; color:var(--text); }
  .btn.go { background:var(--ok); color:#052e16; margin-top:10px; }
  .btn:disabled { opacity:0.55; cursor:not-allowed; }
  input[type=file] { display:none; }
  .row { display:flex; gap:10px; align-items:center; justify-content:space-between; margin-top:10px; font-size:0.86rem; color:var(--muted); }
  .canvas-box { position:relative; margin-top:10px; border-radius:10px; overflow:hidden; background:#020617; touch-action:none; }
  canvas { display:block; width:100%; height:auto; }
  .hint { font-size:0.76rem; color:var(--muted); margin-top:6px; line-height:1.35; }
  .score { font-size:2.3rem; font-weight:800; line-height:1.1; font-variant-numeric:tabular-nums; }
  .badge { display:inline-block; padding:5px 11px; border-radius:999px; font-size:0.8rem; font-weight:700; }
  img.crop { width:100%; max-height:240px; object-fit:contain; border-radius:10px; background:#fff; margin-top:10px; }
  table { width:100%; border-collapse:collapse; font-size:0.84rem; margin-top:8px; }
  td { padding:6px 4px; border-bottom:1px solid var(--line); }
  td:last-child { text-align:right; font-variant-numeric:tabular-nums; }
  details summary { cursor:pointer; color:var(--accent); font-size:0.85rem; margin-top:8px; }
  .hist-item { display:flex; justify-content:space-between; align-items:center; padding:7px 0; border-bottom:1px solid var(--line); font-size:0.83rem; }
  .hist-item:last-child { border-bottom:0; }
  .link-btn { background:none; border:0; color:var(--muted); font-size:0.78rem; cursor:pointer; text-decoration:underline; padding:0; }
  .hidden { display:none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Saat Çizimi Destek</h1>
    <span class="pill" id="srvPill">Kontrol ediliyor…</span>
  </header>

  <div class="card warn" id="disc">
    Bu araç tanı koymaz. Çıktı, yalnızca uzman (çocuk psikiyatrisi / nöropsikoloji) değerlendirmesini desteklemek amacıyla kullanılabilir. Fotoğraflar sunucuda saklanmaz.
  </div>

  <div class="card">
    <div class="grid2">
      <label class="btn" for="cam">📷 Kamera</label>
      <label class="btn sec" for="gal">🖼️ Galeri</label>
    </div>
    <input id="cam" type="file" accept="image/*" capture="environment">
    <input id="gal" type="file" accept="image/*">

    <div id="previewWrap" class="hidden">
      <div class="canvas-box"><canvas id="prevCanvas"></canvas></div>
      <div class="hint" id="boxHint">Otomatik saat bulucu aktif. İsterseniz parmakla saatin etrafına kutu çizebilirsiniz.</div>
      <div class="row">
        <label><input type="checkbox" id="tta"> Hassas mod (TTA ±2°)</label>
        <button type="button" class="link-btn hidden" id="clearBoxBtn">Kutuyu sıfırla</button>
      </div>
      <button type="button" class="btn go" id="runBtn">Analiz Et</button>
    </div>

    <div class="row">
      <span id="statusTxt">Fotoğraf seçin veya çekin</span>
      <span id="sizeTxt"></span>
    </div>
  </div>

  <div class="card hidden" id="resultCard">
    <div id="okBlock">
      <div class="row" style="margin-top:0;">
        <div>
          <div style="color:var(--muted);font-size:0.78rem;">Karar Destek Skoru</div>
          <div class="score" id="probVal">—</div>
        </div>
        <span class="badge" id="bandBadge">—</span>
      </div>
      <div class="hint" id="metaLine"></div>
      <img id="cropImg" class="crop" alt="Bulunan saat bölgesi">
      <table id="featTop"></table>
      <details id="featMore" class="hidden">
        <summary>Tüm geometrik öznitelikleri göster</summary>
        <table id="featAll"></table>
      </details>
    </div>
    <div id="errBlock" class="hidden" style="color:#fca5a5;font-size:0.9rem;line-height:1.45;"></div>
  </div>

  <div class="card hidden" id="histCard">
    <div class="row" style="margin-top:0;">
      <strong style="font-size:0.9rem;">Son Analizler (cihaz içi)</strong>
      <button type="button" class="link-btn" id="clearHistBtn">Temizle</button>
    </div>
    <div id="histList" style="margin-top:6px;"></div>
  </div>
</div>

<script>
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js').catch(() => {});
}

const $ = id => document.getElementById(id);
const srvPill = $('srvPill'), statusTxt = $('statusTxt'), sizeTxt = $('sizeTxt');
const prevWrap = $('previewWrap'), canvas = $('prevCanvas'), ctx = canvas.getContext('2d');
const boxHint = $('boxHint'), clearBoxBtn = $('clearBoxBtn'), runBtn = $('runBtn');

let uploadBlob = null, previewImg = null, userBox = null, dragStart = null;

async function checkHealth() {
  try {
    const r = await fetch('/api/v1/health');
    const d = await r.json();
    srvPill.textContent = `Çevrimiçi · ${d.exp_id || d.model_exp_id || 'model'}`;
    srvPill.classList.add('on');
  } catch {
    srvPill.textContent = 'Sunucuya ulaşılamıyor';
  }
}
checkHealth();

function resizeToJpeg(file, maxSide = 1600, quality = 0.85) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      let w = img.naturalWidth, h = img.naturalHeight;
      const scale = Math.min(1, maxSide / Math.max(w, h));
      w = Math.max(1, Math.round(w * scale));
      h = Math.max(1, Math.round(h * scale));
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      c.getContext('2d').drawImage(img, 0, 0, w, h);
      c.toBlob(blob => blob ? resolve({ blob, img, w, h }) : reject(new Error('JPEG dönüşümü başarısız')), 'image/jpeg', quality);
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('Görüntü okunamadı')); };
    img.src = url;
  });
}

function drawPreview() {
  if (!previewImg) return;
  const maxW = 490;
  const scale = Math.min(1, maxW / previewImg.naturalWidth);
  canvas.width = Math.round(previewImg.naturalWidth * scale);
  canvas.height = Math.round(previewImg.naturalHeight * scale);
  ctx.drawImage(previewImg, 0, 0, canvas.width, canvas.height);
  if (userBox) {
    const [xc, yc, bw, bh] = userBox;
    const x = (xc - bw / 2) * canvas.width, y = (yc - bh / 2) * canvas.height;
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 3;
    ctx.strokeRect(x, y, bw * canvas.width, bh * canvas.height);
    ctx.fillStyle = 'rgba(56,189,248,0.14)';
    ctx.fillRect(x, y, bw * canvas.width, bh * canvas.height);
  }
}

function relPos(ev) {
  const r = canvas.getBoundingClientRect();
  return [
    Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)),
    Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height)),
  ];
}

canvas.addEventListener('pointerdown', ev => {
  if (!previewImg) return;
  canvas.setPointerCapture(ev.pointerId);
  dragStart = relPos(ev);
});
canvas.addEventListener('pointermove', ev => {
  if (!dragStart) return;
  const [x1, y1] = dragStart, [x2, y2] = relPos(ev);
  const bw = Math.abs(x2 - x1), bh = Math.abs(y2 - y1);
  if (bw > 0.04 && bh > 0.04) {
    userBox = [(x1 + x2) / 2, (y1 + y2) / 2, bw, bh];
    clearBoxBtn.classList.remove('hidden');
    boxHint.textContent = 'Manuel saat kutusu seçildi (otomatik bulucu yerine kullanılır).';
    drawPreview();
  }
});
canvas.addEventListener('pointerup', () => { dragStart = null; });
clearBoxBtn.addEventListener('click', () => {
  userBox = null;
  clearBoxBtn.classList.add('hidden');
  boxHint.textContent = 'Otomatik saat bulucu aktif. İsterseniz parmakla saatin etrafına kutu çizebilirsiniz.';
  drawPreview();
});

async function onFileSelected(ev) {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  statusTxt.textContent = 'Fotoğraf hazırlanıyor…';
  try {
    const { blob, img, w, h } = await resizeToJpeg(f);
    uploadBlob = blob; previewImg = img; userBox = null;
    clearBoxBtn.classList.add('hidden');
    prevWrap.classList.remove('hidden');
    drawPreview();
    sizeTxt.textContent = `${w}×${h} · ${Math.round(blob.size / 1024)} KB`;
    statusTxt.textContent = 'Analize hazır';
  } catch (e) {
    statusTxt.textContent = e.message || 'Görüntü okunamadı';
  }
  ev.target.value = '';
}
$('cam').addEventListener('change', onFileSelected);
$('gal').addEventListener('change', onFileSelected);

function saveHistory(entry) {
  try {
    const list = JSON.parse(localStorage.getItem('cdt_hist') || '[]');
    list.unshift(entry);
    localStorage.setItem('cdt_hist', JSON.stringify(list.slice(0, 10)));
    renderHistory();
  } catch {}
}

function renderHistory() {
  let list = [];
  try { list = JSON.parse(localStorage.getItem('cdt_hist') || '[]'); } catch {}
  if (!list.length) { $('histCard').classList.add('hidden'); return; }
  $('histCard').classList.remove('hidden');
  $('histList').innerHTML = list.map(x =>
    `<div class="hist-item"><span>${x.ts}</span><span><strong>${x.prob}</strong> · ${x.band}</span></div>`
  ).join('');
}
$('clearHistBtn').addEventListener('click', () => { localStorage.removeItem('cdt_hist'); renderHistory(); });
renderHistory();

runBtn.addEventListener('click', async () => {
  if (!uploadBlob) return;
  runBtn.disabled = true;
  statusTxt.textContent = 'Sunucuda analiz ediliyor…';
  const fd = new FormData();
  fd.append('file', uploadBlob, 'clock.jpg');
  fd.append('detector', 'classic');
  fd.append('tta', $('tta').checked ? 'true' : 'false');
  fd.append('return_images', 'true');
  if (userBox) fd.append('box', userBox.map(v => v.toFixed(4)).join(','));

  try {
    const send = () => fetch('/api/v1/analyze', { method: 'POST', body: fd,
      headers: localStorage.getItem('cdt_token') ? { 'X-Access-Token': localStorage.getItem('cdt_token') } : {} });
    let r = await send();
    if (r.status === 401) {
      const t = prompt('Erişim kodunu girin');
      if (t) { localStorage.setItem('cdt_token', t.trim()); r = await send(); }
    }
    const d = await r.json();
    $('resultCard').classList.remove('hidden');
    if (!r.ok || d.status !== 'ok') {
      $('okBlock').classList.add('hidden');
      const eb = $('errBlock');
      eb.classList.remove('hidden');
      eb.textContent = 'Analiz edilemedi: ' + (d.reason_text || d.detail || d.reason || 'Bilinmeyen hata');
      statusTxt.textContent = 'Tamamlandı (analiz edilemedi)';
      return;
    }
    $('errBlock').classList.add('hidden');
    $('okBlock').classList.remove('hidden');
    $('probVal').textContent = d.prob.toFixed(2);
    const b = $('bandBadge');
    b.textContent = d.band_text;
    b.style.background = d.band === 'yuksek' ? '#7f1d1d' : (d.band === 'dusuk' ? '#14532d' : '#78350f');
    $('metaLine').textContent = `Bulucu: ${d.detector_used} · Süre: ${d.inference_ms} ms`;
    if (d.crop_base64) $('cropImg').src = 'data:image/jpeg;base64,' + d.crop_base64;

    const feats = d.feature_summary || [];
    const top = feats.slice(0, 6);
    $('featTop').innerHTML = top.map(x => `<tr><td>${x.label}</td><td>${x.value ?? '—'}</td></tr>`).join('');
    if (feats.length > 6) {
      $('featMore').classList.remove('hidden');
      $('featAll').innerHTML = feats.slice(6).map(x => `<tr><td>${x.label}</td><td>${x.value ?? '—'}</td></tr>`).join('');
    } else {
      $('featMore').classList.add('hidden');
    }
    statusTxt.textContent = `Tamamlandı (${d.inference_ms} ms)`;
    saveHistory({ ts: new Date().toLocaleTimeString('tr-TR', { hour: '2-digit', minute: '2-digit' }), prob: d.prob.toFixed(2), band: d.band });
  } catch {
    statusTxt.textContent = 'Sunucu bağlantı hatası';
  } finally {
    runBtn.disabled = false;
  }
});
</script>
</body>
</html>"""
