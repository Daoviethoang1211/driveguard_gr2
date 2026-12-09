// Service worker: lưu cache để app mở được khi không có mạng (sau lần mở đầu tiên).
const VERSION = 'dg-v4';
const SHELL = ['./', './index.html', './css/style.css', './js/app.js', './js/detector.js', './js/cnn.js', './js/facecrop.js', './manifest.webmanifest', './icons/icon-192.png'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== VERSION).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  // Mô hình + wasm (MediaPipe, ONNX Runtime, CNN): cache-first (nặng, ít đổi). Còn lại: network-first.
  // Deploy mô hình mới bằng training/export.py --deploy sẽ tăng VERSION nên cache cũ bị xoá.
  const heavy = /\/(models|vendor)\//.test(req.url);
  e.respondWith(heavy
    ? caches.match(req).then((hit) => hit || fetch(req).then((res) => { const cp = res.clone(); caches.open(VERSION).then((c) => c.put(req, cp)); return res; }))
    : fetch(req).then((res) => { const cp = res.clone(); caches.open(VERSION).then((c) => c.put(req, cp)); return res; }).catch(() => caches.match(req)));
});
