const CACHE_NAME = 'retouch-room-shell-v2';
const PRECACHE_ASSETS = [
  './',
  './index.html',
  './about.html',
  './manifest.webmanifest',
  './styles/tokens.css',
  './styles/app.css',
  './assets/icon.svg',
  './assets/icon-192.png',
  './assets/icon-512.png',
  './docs/index.html',
  './docs/ux-audit.html',
  './docs/benchmarks.html',
  './docs/models.html',
  './js/app.js',
  './js/engine/color.js',
  './js/engine/lut.js',
  './js/engine/icc.js',
  './js/engine/rawParser.js',
  './js/engine/rawLoader.js',
  './js/engine/encoders.js',
  './js/engine/samples.js',
  './js/engine/analyzer.js',
  './js/engine/cpuPipeline.js',
  './js/engine/renderer.js',
  './js/engine/storage.js',
  './js/masks/segmentation.js',
  './js/ui/scopes.js',
  './js/workers/exportWorker.js',
  './vendor/ort/ort.webgpu.min.mjs',
  './vendor/ort/ort-wasm-simd-threaded.jsep.mjs',
  './vendor/ort/ort-wasm-simd-threaded.jsep.wasm',
  './vendor/libraw/index.js',
  './vendor/libraw/worker.js',
  './vendor/libraw/libraw.wasm',
  './vendor/models/modnet_uint8.onnx'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME && k !== 'retouch-room-models-v1').map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) {
    return;
  }
  // Large, rarely-changing files (runtimes, models, icons): cache-first.
  // Pages, scripts and styles: network-first so updates to the site reach returning visitors,
  // with the cached copy as the offline fallback.
  const isStatic = url.pathname.includes('/vendor/') || url.pathname.includes('/assets/');
  if (isStatic) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((resp) => {
          if (resp && resp.status === 200) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy));
          }
          return resp;
        });
      })
    );
    return;
  }
  event.respondWith(
    fetch(req)
      .then((resp) => {
        if (resp && resp.status === 200) {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy));
        }
        return resp;
      })
      .catch(() => caches.match(req).then((cached) => cached || (req.mode === 'navigate' ? caches.match('./index.html') : undefined)))
  );
});
