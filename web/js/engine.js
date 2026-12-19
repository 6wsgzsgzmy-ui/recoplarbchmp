// Chargement du modèle d'IA et inférence avec ONNX Runtime Web.
// - GPU (WebGPU, modèle fp16) quand l'appareil le permet : rapide ;
// - CPU (WebAssembly, modèle 8 bits) sinon : plus lent mais universel.
// Le modèle est téléchargé une seule fois puis conservé dans le cache du navigateur.

const ORT_DIR = new URL('../vendor/ort/', import.meta.url).href;
export const MODEL_DIR = new URL('../model/', import.meta.url).href;
const CACHE_PREFIX = 'sylva-model-';
const PENDING_KEY = 'sylva.pendingBackend';

export async function fetchJSON(url) {
  const r = await fetch(url, { cache: 'no-cache' });
  if (!r.ok) throw new Error(`${url} : HTTP ${r.status}`);
  return r.json();
}

// ---------------------------------------------------------------- demi-flottants

function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x03ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export function f16ToF32(buffer) {
  if (typeof Float16Array === 'function') return Float32Array.from(new Float16Array(buffer));
  const u16 = new Uint16Array(buffer);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = halfToFloat(u16[i]);
  return out;
}

// ---------------------------------------------------------------- données du modèle

export async function loadModelData() {
  const [meta, labels, embBuf] = await Promise.all([
    fetchJSON(MODEL_DIR + 'meta.json'),
    fetchJSON(MODEL_DIR + 'labels.json'),
    fetch(MODEL_DIR + 'text_embeds.f16', { cache: 'no-cache' }).then((r) => {
      if (!r.ok) throw new Error(`text_embeds.f16 : HTTP ${r.status}`);
      return r.arrayBuffer();
    }),
  ]);
  const textEmb = f16ToF32(embBuf);
  const expected = (labels.species.length + labels.negatives.length) * meta.embedDim;
  if (textEmb.length !== expected) throw new Error('Données du modèle incohérentes, rechargez la page.');
  return { meta, labels, textEmb };
}

// ---------------------------------------------------------------- choix du moteur

export async function probeWebGPU() {
  const info = { available: false, f16: false, detail: '' };
  if (!('gpu' in navigator)) { info.detail = 'WebGPU absent'; return info; }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) { info.detail = 'aucun adaptateur GPU'; return info; }
    info.available = true;
    info.f16 = adapter.features.has('shader-f16');
    info.detail = info.f16 ? 'WebGPU + fp16' : 'WebGPU sans fp16';
  } catch (e) {
    info.detail = String(e?.message || e);
  }
  return info;
}

/**
 * Moteurs à essayer, dans l'ordre, selon la préférence ('auto' | 'webgpu' | 'wasm') :
 *  - GPU avec calcul 16 bits (fp16) si le GPU sait le faire (« shader-f16 »),
 *  - GPU avec calcul 32 bits (w16 : mêmes poids 16 bits, convertis au chargement) sinon,
 *  - CPU / WebAssembly (q8) en dernier recours.
 */
export function enginePlan(pref, gpu, meta) {
  const v = meta.variants;
  const gpuSteps = [];
  if (gpu.available) {
    if (gpu.f16 && v.fp16) gpuSteps.push({ backend: 'webgpu', variant: 'fp16' });
    if (v.w16) gpuSteps.push({ backend: 'webgpu', variant: 'w16' });
  }
  const cpu = [{ backend: 'wasm', variant: 'q8' }];
  // Si un essai GPU précédent n'est jamais allé au bout (onglet tué, mémoire…), on l'évite en auto.
  const pending = localStorage.getItem(PENDING_KEY) || '';
  const crashed = pending.startsWith('webgpu:') && pending.endsWith(`:${meta.version}`);
  if (pref === 'wasm') return cpu;
  if (pref === 'webgpu') return [...gpuSteps, ...cpu];
  return crashed ? cpu : [...gpuSteps, ...cpu];
}

export function engineLabel(variant) {
  return {
    fp16: 'GPU (WebGPU, calcul 16 bits)',
    w16: 'GPU (WebGPU, calcul 32 bits)',
    q8: 'CPU (WebAssembly, modèle 8 bits)',
  }[variant] || variant;
}

// ---------------------------------------------------------------- cache du modèle

async function openModelCache(version) {
  if (!('caches' in self)) return null;
  try {
    for (const key of await caches.keys()) {
      if (key.startsWith(CACHE_PREFIX) && key !== CACHE_PREFIX + version) await caches.delete(key);
    }
    return await caches.open(CACHE_PREFIX + version);
  } catch {
    return null; // navigation privée, quota…
  }
}

export async function clearModelCache() {
  if (!('caches' in self)) return;
  for (const key of await caches.keys()) {
    if (key.startsWith('sylva-')) await caches.delete(key);
  }
}

export async function isVariantCached(meta, variant) {
  const v = meta.variants[variant];
  if (!v || !('caches' in self)) return false;
  try {
    const cache = await caches.open(CACHE_PREFIX + meta.version);
    for (const p of v.parts) if (!(await cache.match(MODEL_DIR + p.file))) return false;
    return true;
  } catch {
    return false;
  }
}

async function sha256Hex(bytes) {
  const d = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** Télécharge (ou relit depuis le cache) les morceaux du modèle et les réassemble. */
async function fetchModelBytes(meta, variant, onProgress) {
  const v = meta.variants[variant];
  const cache = await openModelCache(meta.version);
  const out = new Uint8Array(v.bytes);
  let offset = 0;
  let loaded = 0;
  let downloaded = false;

  for (const part of v.parts) {
    const url = MODEL_DIR + part.file;
    let resp = cache ? await cache.match(url) : null;
    const fromCache = !!resp;
    if (!resp) {
      resp = await fetch(url, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`Téléchargement du modèle impossible (HTTP ${resp.status}).`);
      downloaded = true;
    }
    let partLoaded = 0;
    if (resp.body && resp.body.getReader) {
      const reader = resp.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (partLoaded + value.byteLength > part.bytes) throw new Error('Morceau du modèle trop grand.');
        out.set(value, offset + partLoaded);
        partLoaded += value.byteLength;
        loaded += value.byteLength;
        onProgress?.({ loaded, total: v.bytes, fromCache });
      }
    } else {
      const b = new Uint8Array(await resp.arrayBuffer());
      out.set(b, offset);
      partLoaded = b.byteLength;
      loaded += b.byteLength;
      onProgress?.({ loaded, total: v.bytes, fromCache });
    }
    if (partLoaded !== part.bytes) {
      if (fromCache && cache) await cache.delete(url);
      throw new Error('Fichier du modèle incomplet, réessayez.');
    }
    if (!fromCache && cache) {
      try {
        await cache.put(url, new Response(out.slice(offset, offset + part.bytes), {
          headers: { 'Content-Type': 'application/octet-stream' },
        }));
      } catch (e) {
        console.warn('[Sylva] mise en cache impossible', e);
      }
    }
    offset += part.bytes;
  }

  if (downloaded && crypto?.subtle) {
    const hash = await sha256Hex(out);
    if (hash !== v.sha256) {
      await clearModelCache();
      throw new Error('Le modèle téléchargé est corrompu, réessayez.');
    }
    try { await navigator.storage?.persist?.(); } catch { /* facultatif */ }
  }
  return out;
}

// ---------------------------------------------------------------- moteur

export class Engine {
  constructor(meta) {
    this.meta = meta;
    this.backend = null;
    this.variant = null;
    this.session = null;
    this.ort = null;
    this.inputName = 'pixel_values';
    this.outputName = 'image_embeds';
    this.lastMs = 0;
  }

  async init(backend, variant, onProgress) {
    if (!this.meta.variants[variant]) throw new Error(`Variante ${variant} absente du modèle.`);
    const bytes = await fetchModelBytes(this.meta, variant, (p) => onProgress?.({ ...p, phase: 'download', backend, variant }));
    onProgress?.({ phase: 'compile', backend, variant });

    const ort = await import(ORT_DIR + (backend === 'webgpu' ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'));
    ort.env.wasm.wasmPaths = ORT_DIR;
    const cores = navigator.hardwareConcurrency || 2;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, cores - 1)) : 1;
    // En mode CPU, l'inférence tourne dans un worker pour garder l'interface fluide.
    ort.env.wasm.proxy = backend === 'wasm';
    ort.env.logLevel = 'error';

    localStorage.setItem(PENDING_KEY, `${backend}:${variant}:${this.meta.version}`);
    let session;
    try {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: [backend],
        graphOptimizationLevel: 'all',
      });
    } catch (e) {
      localStorage.removeItem(PENDING_KEY);
      throw new Error(`Moteur ${backend === 'webgpu' ? 'GPU' : 'CPU'} indisponible : ${e?.message || e}`);
    }
    this.ort = ort;
    this.session = session;
    this.backend = backend;
    this.variant = variant;
    this.inputName = session.inputNames?.[0] || this.inputName;
    this.outputName = session.outputNames?.[0] || this.outputName;

    // Préchauffage + contrôle : une sortie non finie signale un moteur défaillant.
    const S = this.meta.imageSize;
    const probe = new Float32Array(3 * S * S);
    for (let i = 0; i < probe.length; i++) probe[i] = Math.sin(i * 0.013) * 0.8;
    const t0 = performance.now();
    const out = await this.embed(probe);
    this.warmupMs = performance.now() - t0;
    let norm = 0;
    for (let i = 0; i < out.length; i++) norm += out[i] * out[i];
    if (!Number.isFinite(norm) || norm <= 1e-8 || out.length !== this.meta.embedDim) {
      await this.dispose();
      localStorage.removeItem(PENDING_KEY);
      throw new Error(`Le moteur ${backend} renvoie des résultats invalides.`);
    }
    localStorage.removeItem(PENDING_KEY);
    return this;
  }

  /** pixels : Float32Array [3, S, S] normalisé. Renvoie l'empreinte de l'image (Float32Array). */
  async embed(pixels) {
    const S = this.meta.imageSize;
    const t0 = performance.now();
    const input = new this.ort.Tensor('float32', pixels, [1, 3, S, S]);
    const results = await this.session.run({ [this.inputName]: input });
    const out = results[this.outputName];
    const data = out.data instanceof Float32Array ? out.data.slice() : Float32Array.from(out.data);
    try { out.dispose?.(); } catch { /* rien */ }
    this.lastMs = performance.now() - t0;
    return data;
  }

  async dispose() {
    try { await this.session?.release?.(); } catch { /* rien */ }
    this.session = null;
    this.backend = null;
    this.variant = null;
  }
}
