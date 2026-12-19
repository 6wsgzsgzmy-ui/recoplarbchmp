// Service worker de Sylva : fonctionnement hors ligne + isolation cross-origin
// (nécessaire au calcul multi-cœurs du moteur CPU). Le modèle lui-même est mis en cache par l'app.

const BUILD = '__BUILD_ID__';
const SHELL_CACHE = `sylva-shell-${BUILD}`;
const VENDOR_CACHE = `sylva-vendor-${BUILD}`;
const DATA_CACHE = 'sylva-data';

const SHELL = [
  './',
  './index.html',
  './styles.css',
  './manifest.webmanifest',
  './js/app.js',
  './js/engine.js',
  './js/recognizer.js',
  './js/camera.js',
  './js/info.js',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/apple-touch-icon.png',
];

const SCOPE_PATH = new URL(self.registration.scope).pathname;

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL_CACHE);
    await cache.addAll(SHELL.map((u) => new Request(u, { cache: 'reload' })));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      const old = (key.startsWith('sylva-shell-') && key !== SHELL_CACHE)
        || (key.startsWith('sylva-vendor-') && key !== VENDOR_CACHE);
      if (old) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

/** Ajoute les en-têtes qui rendent la page « cross-origin isolated ». */
function isolate(response) {
  if (!response || response.status === 0 || response.type === 'opaque' || response.type === 'opaqueredirect') return response;
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

async function cacheFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(request, { ignoreSearch: true });
  if (hit) return hit;
  const response = await fetch(request);
  if (response.ok) cache.put(request, response.clone()).catch(() => {});
  return response;
}

async function networkFirst(request, cacheName, timeoutMs = 4000) {
  const cache = await caches.open(cacheName);
  try {
    const response = await Promise.race([
      fetch(request, { cache: 'no-cache' }),
      new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), timeoutMs)),
    ]);
    if (response.ok) cache.put(request, response.clone()).catch(() => {});
    return response;
  } catch (e) {
    const hit = await cache.match(request, { ignoreSearch: true });
    if (hit) return hit;
    throw e;
  }
}

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return; // Wikipédia, Pl@ntNet : comportement normal
  if (request.headers.has('range')) return;
  const path = url.pathname.startsWith(SCOPE_PATH) ? url.pathname.slice(SCOPE_PATH.length) : url.pathname;

  // Morceaux du modèle : l'app les télécharge et les met elle-même en cache.
  if (/\.part\d+\.bin$/.test(path)) return;

  let handler;
  if (request.mode === 'navigate' && (path === '' || path === 'index.html')) {
    handler = caches.open(SHELL_CACHE)
      .then((c) => c.match('./index.html'))
      .then((hit) => hit || fetch(request));
  } else if (path.startsWith('model/')) {
    handler = networkFirst(request, DATA_CACHE);
  } else if (path.startsWith('vendor/')) {
    handler = cacheFirst(request, VENDOR_CACHE);
  } else {
    handler = cacheFirst(request, SHELL_CACHE);
  }
  event.respondWith(handler.then(isolate));
});
