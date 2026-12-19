// Descriptions (Wikipédia en français) et avis facultatif de Pl@ntNet.

import { MODEL_DIR, fetchJSON } from './engine.js';

const WIKI_API = 'https://fr.wikipedia.org/w/api.php';
const DESC_CACHE_KEY = 'sylva.descriptions.v1';

export function wikiTitle(sci) {
  return sci.replace(/×/g, ' ').split(/\s+/).filter((w) => w && w.toLowerCase() !== 'x').join(' ');
}

export function normalizeSci(sci) {
  return wikiTitle(sci || '').toLowerCase().split(' ').slice(0, 2).join(' ');
}

/** Garde les 1 à 3 premières phrases d'un résumé Wikipédia (même règle que tools/fetch_descriptions.py). */
export function shorten(text, target = 320, hardMax = 460) {
  let t = (text || '').replace(/\s+/g, ' ').trim();
  t = t.replace(/\s*\((?:[^()]*?(?:prononc|API|\/)[^()]*?)\)/g, '');
  const sentences = t.split(/(?<=[.!?…])\s+(?=[A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇŒ«"])/);
  let out = '';
  for (const s of sentences) {
    if (!out) out = s;
    else if (out.length + 1 + s.length <= target) out += ' ' + s;
    else break;
  }
  if (out.length > hardMax) {
    const cut = out.lastIndexOf(' ', hardMax - 1);
    out = out.slice(0, cut > 0 ? cut : hardMax - 1).replace(/[,;:\s]+$/, '') + '…';
  }
  return out;
}

export class Descriptions {
  constructor() {
    this.bundled = {};
    this.live = {};
    try { this.live = JSON.parse(localStorage.getItem(DESC_CACHE_KEY) || '{}'); } catch { this.live = {}; }
    this.pending = new Map();
  }

  async load() {
    try {
      this.bundled = await fetchJSON(MODEL_DIR + 'descriptions.json');
    } catch {
      this.bundled = {};
    }
  }

  /** Renvoie immédiatement la description si on l'a déjà (embarquée ou en cache). */
  peek(sci) {
    return this.bundled[sci] || this.live[sci] || null;
  }

  /** Description complète : embarquée, sinon Wikipédia en direct (si connecté). */
  async get(species) {
    const known = this.peek(species.sci);
    if (known) return known;
    if (!navigator.onLine) return null;
    if (this.pending.has(species.sci)) return this.pending.get(species.sci);
    const job = (async () => {
      for (const title of [wikiTitle(species.sci), species.fr].filter(Boolean)) {
        try {
          const d = await fetchWikipedia(title);
          if (d) {
            this.live[species.sci] = d;
            this.persist();
            return d;
          }
        } catch { /* réseau capricieux : on essaie le titre suivant */ }
      }
      return null;
    })();
    this.pending.set(species.sci, job);
    try { return await job; } finally { this.pending.delete(species.sci); }
  }

  persist() {
    try {
      const keys = Object.keys(this.live);
      if (keys.length > 300) for (const k of keys.slice(0, keys.length - 300)) delete this.live[k];
      localStorage.setItem(DESC_CACHE_KEY, JSON.stringify(this.live));
    } catch { /* stockage plein : sans gravité */ }
  }
}

async function fetchWikipedia(title) {
  const params = new URLSearchParams({
    action: 'query', format: 'json', formatversion: '2', origin: '*',
    prop: 'extracts|pageimages|info|pageprops', exintro: '1', explaintext: '1',
    piprop: 'thumbnail', pithumbsize: '480', inprop: 'url', ppprop: 'disambiguation',
    redirects: '1', titles: title,
  });
  const r = await fetch(`${WIKI_API}?${params}`, { signal: AbortSignal.timeout?.(8000) });
  if (!r.ok) return null;
  const j = await r.json();
  const page = j?.query?.pages?.[0];
  if (!page || page.missing || page.invalid || page.pageprops?.disambiguation !== undefined) return null;
  const x = shorten(page.extract || '');
  if (x.length < 40) return null;
  return {
    t: page.title,
    x,
    u: page.fullurl || `https://fr.wikipedia.org/wiki/${encodeURIComponent(page.title.replace(/ /g, '_'))}`,
    i: page.thumbnail?.source || null,
  };
}

// ---------------------------------------------------------------- Pl@ntNet (facultatif)

const PLANTNET_KEY = 'sylva.plantnetKey';

export class PlantNet {
  constructor() {
    this.key = localStorage.getItem(PLANTNET_KEY) || '';
    this.busy = false;
    this.lastSci = null;
    this.lastAt = 0;
    this.remaining = null;
    this.error = null;
  }

  get enabled() {
    return !!this.key;
  }

  setKey(key) {
    this.key = (key || '').trim();
    if (this.key) localStorage.setItem(PLANTNET_KEY, this.key);
    else localStorage.removeItem(PLANTNET_KEY);
    this.error = null;
    this.lastSci = null;
  }

  /** Un appel au plus toutes les quelques secondes, et seulement quand la vue a changé d'espèce. */
  shouldAsk(sci, now) {
    if (!this.enabled || this.busy || !navigator.onLine) return false;
    if (this.error && now - this.lastAt < 60000) return false;
    if (sci !== this.lastSci) return now - this.lastAt > 4000;
    return now - this.lastAt > 30000;
  }

  async identify(blob, sci) {
    this.busy = true;
    this.lastSci = sci;
    this.lastAt = performance.now();
    try {
      const form = new FormData();
      form.append('images', blob, 'vue.jpg');
      form.append('organs', 'auto');
      const params = new URLSearchParams({
        'api-key': this.key, lang: 'fr', 'nb-results': '3', 'include-related-images': 'false',
      });
      const r = await fetch(`https://my-api.plantnet.org/v2/identify/all?${params}`, {
        method: 'POST', body: form, signal: AbortSignal.timeout?.(20000),
      });
      if (r.status === 404) { this.error = null; return []; } // aucune espèce reconnue
      if (r.status === 401 || r.status === 403) throw new Error('clé refusée (vérifiez la clé et le domaine autorisé)');
      if (r.status === 429) throw new Error('quota journalier atteint');
      if (!r.ok) throw new Error(`erreur ${r.status}`);
      const j = await r.json();
      this.remaining = j.remainingIdentificationRequests ?? this.remaining;
      this.error = null;
      return (j.results || []).map((x) => ({
        sci: x.species?.scientificNameWithoutAuthor || '',
        fr: x.species?.commonNames?.[0] || '',
        family: x.species?.family?.scientificNameWithoutAuthor || '',
        score: x.score || 0,
      })).filter((x) => x.sci);
    } catch (e) {
      this.error = e?.name === 'TypeError' ? 'connexion refusée (domaine non autorisé ?)' : (e?.message || String(e));
      throw e;
    } finally {
      this.busy = false;
    }
  }
}
