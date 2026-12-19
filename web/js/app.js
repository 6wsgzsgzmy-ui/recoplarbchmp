// Sylva : reconnaissance en direct des plantes, fleurs, arbres et champignons.
import {
  loadModelData, probeWebGPU, enginePlan, engineLabel, Engine, clearModelCache, isVariantCached, fetchJSON, MODEL_DIR,
} from './engine.js';
import { Recognizer, TUNING } from './recognizer.js';
import { Camera, toTensor } from './camera.js';
import { Descriptions, PlantNet, normalizeSci } from './info.js';

const MIN_INTERVAL = 180; // ms entre deux analyses (au plus ~5 images/s, pour ménager la batterie)
const KEEP_RESULT_MS = 1500; // garde le dernier résultat affiché quand l'image devient un instant ambiguë

const CAT = {
  arbre: { icon: '🌳', label: 'Arbre' },
  arbuste: { icon: '🌿', label: 'Arbuste' },
  fleur: { icon: '🌸', label: 'Fleur' },
  plante: { icon: '🌱', label: 'Plante' },
  champignon: { icon: '🍄', label: 'Champignon' },
  lichen: { icon: '🪨', label: 'Lichen' },
};
const TOX = {
  mortel: { icon: '☠️', label: 'Mortel', text: 'Espèce mortelle.' },
  toxique: { icon: '⚠️', label: 'Toxique', text: 'Espèce toxique.' },
  irritant: { icon: '⚠️', label: 'Irritant', text: 'Peut irriter la peau ou provoquer des allergies.' },
};
const TOX_RANK = { '': 0, irritant: 1, toxique: 2, mortel: 3 };

const $ = (id) => document.getElementById(id);
const el = Object.fromEntries([
  'app', 'video', 'reticle', 'statusPill', 'statusText', 'torchBtn', 'settingsBtn', 'zoomBtn', 'pauseBtn',
  'card', 'hintIcon', 'hintText', 'hintSub', 'catChip', 'toxChip', 'sourceChip', 'confText', 'thumb', 'nameEl',
  'sciEl', 'famEl', 'confBar', 'caution', 'descText', 'descLink', 'plantnetLine', 'altsBox', 'altsList', 'intro',
  'introProgress', 'introBar', 'introProgressText', 'introError', 'startBtn', 'introNote', 'toast', 'settings',
  'engineInfo', 'originCode', 'plantnetKey', 'plantnetSave', 'plantnetInfo', 'aboutText', 'selftestText', 'clearCache',
  'resumeBtn',
].map((id) => [id, $(id)]));

const S = {
  data: null, recognizer: null, engine: null, camera: null, desc: null, plantnet: null, gpu: null,
  enginePref: localStorage.getItem('sylva.engine') || 'auto',
  engineState: 'idle', engineProgress: null, engineError: null, engineRetries: 0,
  running: false, looping: false, paused: false, autoPaused: false,
  shown: null, lastConfidentAt: 0, altsKey: '',
  fps: 0, lastAnalysis: 0,
  plantnetFor: null, plantnetResults: null, plantnetPendingFor: null,
  zoomLevels: [1, 2, 3], zoomIdx: 0,
};

const pct = (x) => `${Math.round(x * 100)} %`;
const mb = (b) => (b / 1e6).toFixed(0);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));

if (new URLSearchParams(location.search).has('debug')) window.sylva = S; // inspection depuis la console

boot();

// ================================================================= démarrage

async function boot() {
  wireUI();
  if (await setupServiceWorker()) return; // la page se recharge
  setIntroNote();
  try {
    S.data = await loadModelData();
  } catch (e) {
    console.error(e);
    showIntroError(`Impossible de charger les données de Sylva (${e.message}). Vérifiez votre connexion puis relancez l'app.`);
    el.startBtn.textContent = 'Réessayer';
    el.startBtn.onclick = () => location.reload();
    return;
  }
  const { meta, labels, textEmb } = S.data;
  S.recognizer = new Recognizer(meta, labels, textEmb);
  S.desc = new Descriptions();
  S.desc.load();
  S.plantnet = new PlantNet();
  S.camera = new Camera(el.video);
  fillSettings();
  if (meta.randomWeights) toast('Modèle de TEST (poids aléatoires) : les résultats n’ont aucun sens.', 7000);
  Promise.all(['q8', 'fp16', 'w16'].map((v) => isVariantCached(meta, v))).then((cached) => {
    if (cached.some(Boolean)) el.introNote.textContent = 'Modèle déjà installé : Sylva fonctionne aussi hors connexion.';
  });
  startEngine();
  if (localStorage.getItem('sylva.autostart') === '1') startCamera(true);
}

/** Service worker : hors ligne + isolation (calcul multi-cœurs). Renvoie true si la page se recharge. */
async function setupServiceWorker() {
  if (!('serviceWorker' in navigator) || !window.isSecureContext) return false;
  try {
    if (sessionStorage.getItem('sylva.coi') === '1' && !self.crossOriginIsolated) {
      localStorage.setItem('sylva.coiUnsupported', '1'); // inutile de réessayer à chaque lancement
    }
    const wantsReload = () => !self.crossOriginIsolated
      && !sessionStorage.getItem('sylva.coi') && !localStorage.getItem('sylva.coiUnsupported');
    const reg = await navigator.serviceWorker.register('./sw.js', { scope: './' });
    if (!navigator.serviceWorker.controller) {
      const claimed = await new Promise((resolve) => {
        const timer = setTimeout(() => resolve(false), 4000);
        navigator.serviceWorker.addEventListener('controllerchange', () => { clearTimeout(timer); resolve(true); }, { once: true });
      });
      if (!claimed) return false;
    }
    if (wantsReload()) {
      sessionStorage.setItem('sylva.coi', '1');
      location.reload();
      return true;
    }
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      toast('Nouvelle version de Sylva installée : elle sera active au prochain lancement.', 5000);
    });
    reg.update?.().catch(() => {});
  } catch (e) {
    console.warn('[Sylva] service worker', e);
  }
  return false;
}

async function startEngine() {
  const { meta } = S.data;
  const gen = (S.engineGen = (S.engineGen || 0) + 1);
  S.engineState = 'loading';
  S.engineError = null;
  S.engineProgress = null;
  renderEngineProgress();
  if (!S.gpu) S.gpu = await probeWebGPU();
  let lastErr = null;
  for (const { backend, variant } of enginePlan(S.enginePref, S.gpu, meta)) {
    try {
      const eng = new Engine(meta);
      await eng.init(backend, variant, (p) => {
        if (gen !== S.engineGen) return;
        S.engineProgress = p;
        renderEngineProgress();
      });
      if (gen !== S.engineGen) { // un autre démarrage a été demandé entre-temps
        eng.dispose();
        return;
      }
      retire(S.engine);
      S.engine = eng;
      S.engineState = 'ready';
      S.engineProgress = null;
      S.recognizer.reset();
      renderEngineProgress();
      fillSettings();
      return;
    } catch (e) {
      console.warn('[Sylva] moteur', backend, variant, e);
      lastErr = e;
      if (gen !== S.engineGen) return;
    }
  }
  S.engineState = 'error';
  S.engineError = lastErr;
  renderEngineProgress();
}

/** Libère un moteur remplacé, après la fin de l'analyse en cours s'il y en a une. */
function retire(engine) {
  if (!engine) return;
  if (engine.busy) engine.retired = true;
  else engine.dispose();
}

async function onEngineFailure(e) {
  console.error('[Sylva] inférence', e);
  const failed = S.engine?.backend;
  retire(S.engine);
  S.engine = null;
  if (S.engineRetries++ > 2) {
    S.engineState = 'error';
    S.engineError = e;
    renderEngineProgress();
    return;
  }
  if (failed === 'webgpu') {
    toast('Le GPU a rencontré un problème : passage au moteur CPU.');
    S.gpu = { ...S.gpu, available: false };
  }
  startEngine();
}

async function startCamera(auto = false) {
  if (!S.camera) return;
  el.introError.hidden = true;
  el.startBtn.disabled = true;
  try {
    await S.camera.start();
    localStorage.setItem('sylva.autostart', '1');
    el.app.dataset.phase = 'live';
    S.running = true;
    setPaused(false);
    el.torchBtn.hidden = !S.camera.hasTorch;
    loop();
  } catch (e) {
    console.warn('[Sylva] caméra', e);
    if (e?.name === 'NotAllowedError') localStorage.removeItem('sylva.autostart');
    if (!auto) showIntroError(cameraError(e));
  } finally {
    el.startBtn.disabled = false;
  }
}

function cameraError(e) {
  switch (e?.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'L’accès à la caméra a été refusé. Autorisez la caméra pour ce site dans les réglages de Safari (menu de la barre d’adresse > Réglages du site web), puis réessayez.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'Aucune caméra disponible sur cet appareil.';
    case 'NotReadableError':
      return 'La caméra est utilisée par une autre app. Fermez-la puis réessayez.';
    case 'InsecureContext':
      return 'La caméra n’est accessible que via une adresse sécurisée (https://).';
    default:
      return `Impossible de démarrer la caméra (${e?.message || e}).`;
  }
}

// ================================================================= boucle d'analyse

async function loop() {
  if (S.looping) return;
  S.looping = true;
  const { meta } = S.data;
  try {
    while (S.running) {
      const t0 = performance.now();
      if (!S.paused && !document.hidden) {
        if (!S.engine) {
          renderHint(S.engineState === 'error' ? 'error' : 'loading');
        } else if (S.camera.ready) {
          const img = S.camera.grab(meta.imageSize, el.reticle.getBoundingClientRect());
          if (img) {
            const { tensor, luminance } = toTensor(img, meta.mean, meta.std);
            if (luminance < 0.035) {
              S.recognizer.reset();
              renderHint('dark');
            } else {
              let emb = null;
              const eng = S.engine;
              eng.busy = true;
              try {
                emb = await eng.embed(tensor);
              } catch (e) {
                if (eng === S.engine) await onEngineFailure(e);
              } finally {
                eng.busy = false;
                if (eng.retired) eng.dispose();
              }
              if (emb && !S.paused) render(S.recognizer.update(emb, performance.now()));
            }
            const now = performance.now();
            if (S.lastAnalysis) {
              const inst = 1000 / Math.max(1, now - S.lastAnalysis);
              S.fps = S.fps ? S.fps * 0.85 + inst * 0.15 : inst;
            }
            S.lastAnalysis = now;
          }
        }
        updateStatus();
      }
      await sleep(Math.max(0, MIN_INTERVAL - (performance.now() - t0)));
      await nextFrame();
    }
  } finally {
    S.looping = false;
  }
}

// ================================================================= affichage

function render(res) {
  const now = performance.now();
  if (res.state === 'none') return renderHint('none', res);
  if (res.state === 'uncertain') {
    if (S.shown && S.shown.source === 'local' && now - S.lastConfidentAt < KEEP_RESULT_MS) return;
    return renderHint('uncertain', res);
  }
  S.lastConfidentAt = now;
  if (res.state === 'genus') {
    showSpecies(genusSpecies(res.genus, res.main.species), res.genusMass, 'genus', res.others, 'local');
  } else {
    showSpecies(res.main.species, res.main.p, res.state, res.others, 'local');
  }
  maybeAskPlantNet();
}

function renderHint(kind, res) {
  const icons = { none: '🔎', uncertain: '🌿', dark: '🌙', loading: '⏳', error: '⚠️' };
  let text = 'Visez une plante, une fleur, un arbre ou un champignon.';
  let sub = '';
  if (kind === 'none' && res?.seen) sub = `Je vois plutôt : ${res.seen.fr.toLowerCase()}.`;
  if (kind === 'uncertain') {
    text = 'Analyse en cours…';
    sub = 'Rapprochez-vous et centrez une seule plante dans le viseur.';
    if (res?.main) sub += ` Piste : ${res.main.species.fr} (${pct(res.main.p)}).`;
  }
  if (kind === 'dark') {
    text = 'Image trop sombre.';
    sub = S.camera?.hasTorch ? 'Allumez la lampe ou rapprochez-vous de la lumière.' : 'Rapprochez-vous de la lumière.';
  }
  if (kind === 'loading') {
    text = 'Préparation du modèle d’IA…';
    sub = progressText();
  }
  if (kind === 'error') {
    text = 'Le modèle n’a pas pu démarrer.';
    sub = `${S.engineError?.message || ''} Essayez le moteur CPU dans les réglages.`;
  }
  S.shown = null;
  S.altsKey = '';
  el.card.classList.remove('expanded');
  el.card.dataset.mode = 'hint';
  setText(el.hintIcon, icons[kind] || '🔎');
  setText(el.hintText, text);
  setText(el.hintSub, sub);
  el.reticle.dataset.state = kind === 'uncertain' || kind === 'loading' ? 'searching' : 'idle';
}

function genusSpecies(genus, example) {
  const members = S.recognizer.genusMembers.get(genus).map((i) => S.data.labels.species[i]);
  const words = members.map((m) => m.fr.split(/[\s']/)[0]);
  const common = words.every((w) => w.toLowerCase() === words[0].toLowerCase()) ? words[0] : null;
  const worst = members.reduce((acc, m) => (TOX_RANK[m.tox] > TOX_RANK[acc] ? m.tox : acc), '');
  return {
    sci: genus,
    sciDisplay: `${genus} sp.`,
    fr: common ? `${common} (espèce à préciser)` : `Genre ${genus}`,
    frShort: common,
    cat: example.cat,
    fam: example.fam,
    famFr: example.famFr,
    tox: worst,
    note: worst ? `Ce genre compte des espèces ${worst === 'mortel' ? 'mortelles' : worst === 'toxique' ? 'toxiques' : 'irritantes'}.` : '',
    isGenus: true,
  };
}

function showSpecies(sp, p, kind, others, source) {
  const key = `${source}:${kind === 'genus' ? 'g' : 's'}:${sp.sci}`;
  const changed = !S.shown || S.shown.key !== key;
  el.card.dataset.mode = 'result';
  if (changed) {
    S.shown = { key, sp, source, since: performance.now() };
    const cat = CAT[sp.cat] || CAT.plante;
    setText(el.catChip, `${cat.icon} ${cat.label}`);
    const tox = TOX[sp.tox];
    el.toxChip.hidden = !tox;
    if (tox) {
      setText(el.toxChip, `${tox.icon} ${tox.label}`);
      el.toxChip.dataset.level = sp.tox;
    }
    el.sourceChip.hidden = source === 'local';
    setText(el.sourceChip, source === 'plantnet' ? 'Selon Pl@ntNet' : 'Choix manuel');
    setText(el.nameEl, sp.fr);
    el.nameEl.classList.remove('swap');
    void el.nameEl.offsetWidth;
    el.nameEl.classList.add('swap');
    setText(el.sciEl, sp.sciDisplay || sp.sci);
    setText(el.famEl, sp.famFr || '');
    renderCaution(sp);
    renderDescription(sp);
    renderPlantNetLine();
  }
  const word = kind === 'genus' ? 'Genre probable'
    : source === 'plantnet' ? 'Pl@ntNet'
      : p >= 0.7 ? 'Très probable' : p >= TUNING.sure ? 'Probable' : 'Possible';
  setText(el.confText, `${word} · ${pct(p)}`);
  el.confBar.style.width = `${Math.max(4, Math.round(p * 100))}%`;
  el.card.dataset.level = p >= TUNING.sure ? 'high' : 'low';
  el.reticle.dataset.state = S.paused ? 'paused'
    : sp.tox === 'mortel' ? 'danger' : p >= TUNING.sure ? 'found' : 'searching';
  if (others) renderAlternatives(others);
}

function renderCaution(sp) {
  const short = [];
  const detail = [];
  if (sp.cat === 'champignon') {
    short.push(['b', '🍄 Ne consommez jamais un champignon identifié par une application.']);
    detail.push(['', 'Faites toujours vérifier votre cueillette par un pharmacien ou une association mycologique. Après un repas de champignons, au moindre symptôme : appelez le 15 ou un centre antipoison.']);
    if (sp.note) detail.push(['', sp.note]);
    if (TOX[sp.tox]) detail.push(['b', `${TOX[sp.tox].icon} ${TOX[sp.tox].text}`]);
  } else if (sp.note) {
    short.push(['', sp.note]);
    if (TOX[sp.tox]) detail.push(['b', `${TOX[sp.tox].icon} ${TOX[sp.tox].text}`]);
  } else if (TOX[sp.tox]) {
    short.push(['b', `${TOX[sp.tox].icon} ${TOX[sp.tox].text}`]);
  }
  el.caution.replaceChildren();
  if (!short.length && !detail.length) {
    el.caution.hidden = true;
    return;
  }
  for (const [style, text] of short) el.caution.append(para(text, style));
  for (const [style, text] of detail) el.caution.append(para(text, style, 'detail'));
  el.caution.dataset.level = sp.tox === 'mortel' ? 'mortel' : 'toxique';
  el.caution.hidden = false;
}

function para(text, style, cls) {
  const p = document.createElement('p');
  if (cls) p.className = cls;
  if (style === 'b') {
    const b = document.createElement('b');
    b.textContent = text;
    p.append(b);
  } else {
    p.textContent = text;
  }
  return p;
}

function renderDescription(sp) {
  const key = sp.sci;
  S.descFor = key;
  const fill = (d) => {
    if (S.descFor !== key) return;
    el.descText.classList.remove('placeholder');
    setText(el.descText, d.x);
    el.descLink.href = d.u;
    el.descLink.hidden = false;
    if (d.i && navigator.onLine) {
      if (el.thumb.getAttribute('src') !== d.i) el.thumb.src = d.i;
      el.thumb.hidden = false;
    } else {
      el.thumb.hidden = true;
    }
  };
  el.descLink.hidden = true;
  el.thumb.hidden = true;
  const known = S.desc.peek(key);
  if (known) return fill(known);
  el.descText.classList.add('placeholder');
  if (!navigator.onLine) {
    setText(el.descText, `Famille des ${sp.famFr || sp.fam}. Description disponible une fois connecté.`);
    return;
  }
  setText(el.descText, 'Recherche de la description…');
  S.desc.get({ sci: sp.sci, fr: sp.frShort || sp.fr }).then((d) => {
    if (d) fill(d);
    else if (S.descFor === key) setText(el.descText, `Famille des ${sp.famFr || sp.fam}. Pas de description disponible.`);
  });
}

function renderAlternatives(others) {
  const list = others.filter((o) => o.p >= 0.03);
  const key = list.map((o) => o.idx).join(',');
  if (key === S.altsKey) {
    for (const o of list) {
      const span = el.altsList.querySelector(`[data-idx="${o.idx}"] .p`);
      if (span) setText(span, pct(o.p));
    }
    return;
  }
  S.altsKey = key;
  el.altsList.replaceChildren();
  for (const o of list) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'alt';
    b.dataset.idx = String(o.idx);
    b.dataset.p = String(o.p);
    const left = document.createElement('div');
    const name = document.createElement('b');
    name.textContent = o.species.fr;
    const sci = document.createElement('small');
    sci.textContent = o.species.sci;
    left.append(name, sci);
    const right = document.createElement('span');
    right.className = 'p';
    right.textContent = pct(o.p);
    b.append(left, right);
    el.altsList.append(b);
  }
  el.altsBox.hidden = list.length === 0;
}

// ================================================================= Pl@ntNet (facultatif)

function plantNetApplies(sp) {
  return S.plantnet?.enabled && sp && sp.cat !== 'champignon' && sp.cat !== 'lichen';
}

function maybeAskPlantNet() {
  const shown = S.shown;
  if (!shown || shown.source !== 'local' || !plantNetApplies(shown.sp)) return;
  const now = performance.now();
  if (now - shown.since < 1500 || !S.plantnet.shouldAsk(shown.sp.sci, now)) return;
  const sci = shown.sp.sci;
  S.plantnetPendingFor = sci;
  renderPlantNetLine();
  S.camera.snapshotBlob()
    .then((blob) => (blob ? S.plantnet.identify(blob, sci) : []))
    .then((results) => {
      S.plantnetFor = sci;
      S.plantnetResults = results;
    })
    .catch(() => {})
    .finally(() => {
      S.plantnetPendingFor = null;
      renderPlantNetLine();
      fillPlantNetInfo();
    });
}

function renderPlantNetLine() {
  const sp = S.shown?.sp;
  const line = el.plantnetLine;
  if (!plantNetApplies(sp) || S.shown.source === 'plantnet') {
    line.hidden = true;
    return;
  }
  line.hidden = false;
  line.dataset.kind = '';
  line.onclick = null;
  const results = S.plantnetFor === sp.sci ? S.plantnetResults : null;
  if (S.plantnetPendingFor === sp.sci) {
    setText(line, 'Pl@ntNet : analyse en cours…');
  } else if (S.plantnet.error) {
    setText(line, `Pl@ntNet : ${S.plantnet.error}`);
  } else if (!results) {
    setText(line, 'Pl@ntNet : en attente d’une image stable…');
  } else if (!results.length) {
    setText(line, 'Pl@ntNet : aucune espèce reconnue sur cette image.');
  } else {
    const top = results[0];
    if (normalizeSci(top.sci) === normalizeSci(sp.sci)) {
      line.dataset.kind = 'ok';
      setText(line, `✓ Pl@ntNet confirme (${pct(top.score)})`);
    } else {
      line.dataset.kind = 'other';
      setText(line, `Pl@ntNet propose : ${top.fr || top.sci} (${pct(top.score)}) ›`);
      line.onclick = () => showPlantNetSpecies(top);
    }
  }
}

function showPlantNetSpecies(r) {
  const known = S.data.labels.species.find((s) => normalizeSci(s.sci) === normalizeSci(r.sci));
  const sp = known || {
    sci: r.sci, fr: r.fr || r.sci, cat: 'plante', fam: r.family, famFr: r.family, tox: '', note: '',
  };
  setPaused(true);
  showSpecies(sp, r.score, 'plantnet', null, 'plantnet');
}

// ================================================================= contrôles

function setPaused(on, auto = false) {
  S.paused = on;
  S.autoPaused = on && auto;
  S.lastAnalysis = 0;
  if (on) el.video.pause();
  else el.video.play().catch(() => {});
  el.pauseBtn.setAttribute('aria-label', on ? 'Reprendre l’analyse' : 'Mettre en pause');
  if (on) el.reticle.dataset.state = 'paused';
  updateStatus();
}

function toggleExpanded(force) {
  const expand = force ?? !el.card.classList.contains('expanded');
  el.card.classList.toggle('expanded', expand);
  if (expand && !S.paused) setPaused(true, true);
  else if (!expand && S.autoPaused) setPaused(false);
  if (!expand) el.card.scrollTop = 0;
}

function updateStatus() {
  let text;
  let live = '0';
  if (!S.engine && S.engineState === 'error') text = 'Modèle indisponible';
  else if (!S.engine) {
    const p = S.engineProgress;
    text = p?.phase === 'download' && !p.fromCache ? `Modèle ${Math.floor((100 * p.loaded) / p.total)} %` : 'Préparation…';
  } else if (!S.running) text = 'Prêt';
  else if (S.paused) {
    text = 'En pause';
    live = 'paused';
  } else {
    const fps = S.fps >= 0.1 ? ` · ${S.fps.toLocaleString('fr-FR', { maximumFractionDigits: S.fps < 3 ? 1 : 0 })} img/s` : '';
    text = `En direct · ${S.engine.backend === 'webgpu' ? 'GPU' : 'CPU'}${fps}`;
    live = '1';
  }
  setText(el.statusText, text);
  if (el.app.dataset.live !== live) el.app.dataset.live = live;
}

function progressText() {
  const p = S.engineProgress;
  if (S.engineState === 'error') return `Erreur : ${S.engineError?.message || S.engineError}`;
  if (!p) return S.engine ? '' : 'Initialisation…';
  if (p.phase === 'download') {
    const v = Math.floor((100 * p.loaded) / p.total);
    return p.fromCache ? `Chargement du modèle… ${v} %`
      : `Téléchargement du modèle d’IA : ${v} % (${mb(p.loaded)} / ${mb(p.total)} Mo) · une seule fois`;
  }
  return `Démarrage du moteur ${p.backend === 'webgpu' ? 'GPU' : 'CPU'}…`;
}

function renderEngineProgress() {
  const loading = S.engineState === 'loading' && !S.engine;
  el.introProgress.hidden = !loading;
  if (loading) {
    const p = S.engineProgress;
    el.introBar.style.width = p?.phase === 'download' ? `${(100 * p.loaded) / p.total}%` : p ? '100%' : '3%';
    setText(el.introProgressText, progressText());
  }
  if (S.engineState === 'error' && !S.engine && el.app.dataset.phase === 'intro') {
    showIntroError(`Le modèle n’a pas pu démarrer : ${S.engineError?.message || S.engineError}`);
  }
  updateStatus();
}

function showIntroError(msg) {
  el.app.dataset.phase = 'intro';
  S.running = false;
  setText(el.introError, msg);
  el.introError.hidden = false;
}

function setIntroNote() {
  const standalone = matchMedia('(display-mode: standalone)').matches || navigator.standalone;
  const ios = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));
  let txt = 'Premier lancement : le modèle d’IA (100 à 175 Mo) est téléchargé une seule fois. Le Wi-Fi est conseillé.';
  if (ios && !standalone) txt += ' Astuce : touchez Partager puis « Sur l’écran d’accueil » pour l’installer comme une app.';
  el.introNote.textContent = txt;
}

let toastTimer = 0;
function toast(msg, ms = 3500) {
  setText(el.toast, msg);
  el.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.toast.hidden = true; }, ms);
}

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

// ================================================================= réglages

function fillSettings() {
  for (const r of el.settings.querySelectorAll('input[name="engine"]')) r.checked = r.value === S.enginePref;
  const eng = S.engine;
  const engineName = eng ? engineLabel(eng.variant) : 'en préparation';
  const speed = eng?.lastMs ? ` · ${Math.round(eng.lastMs)} ms par image` : '';
  const threads = eng?.backend === 'wasm' ? (self.crossOriginIsolated ? ' · multi-cœurs' : ' · un seul cœur') : '';
  setText(el.engineInfo, `Moteur actuel : ${engineName}${speed}${threads}. Détection GPU : ${S.gpu?.detail || '…'}.`);
  setText(el.originCode, location.hostname || location.origin);
  el.plantnetKey.value = S.plantnet?.key || '';
  fillPlantNetInfo();
  if (S.data) {
    const m = S.data.meta;
    setText(el.aboutText, `Modèle ${m.model.replace('hf-hub:', '')}${m.randomWeights ? ' (TEST, poids aléatoires)' : ''} · ${m.nSpecies} espèces de France · version ${m.version}.`);
  }
}

function fillPlantNetInfo() {
  const pn = S.plantnet;
  if (!pn) return;
  let txt = pn.enabled ? 'Avis Pl@ntNet activé.' : 'Désactivé (aucune clé).';
  if (pn.enabled && pn.remaining != null) txt += ` Identifications restantes aujourd’hui : ${pn.remaining}.`;
  if (pn.enabled && pn.error) txt += ` Dernière erreur : ${pn.error}.`;
  setText(el.plantnetInfo, txt);
}

function wireUI() {
  el.startBtn.addEventListener('click', () => startCamera(false));
  el.pauseBtn.addEventListener('click', () => {
    if (S.paused) {
      el.card.classList.remove('expanded');
      setPaused(false);
    } else setPaused(true);
  });
  el.zoomBtn.addEventListener('click', () => {
    S.zoomIdx = (S.zoomIdx + 1) % S.zoomLevels.length;
    const z = S.zoomLevels[S.zoomIdx];
    S.camera?.setZoom(z);
    setText(el.zoomBtn, `${z}×`);
    S.recognizer?.reset();
  });
  el.torchBtn.addEventListener('click', async () => {
    try {
      await S.camera.setTorch(!S.camera.torchOn);
      el.torchBtn.classList.toggle('on', S.camera.torchOn);
    } catch {
      toast('Lampe indisponible.');
    }
  });

  // Fiche : toucher pour déplier (met l'analyse en pause), glisser vers le haut ou le bas.
  el.card.addEventListener('click', (e) => {
    if (e.target.closest('a, button') || el.card.dataset.mode !== 'result') return;
    toggleExpanded();
  });
  let touchY = null;
  el.card.addEventListener('touchstart', (e) => { touchY = e.touches[0].clientY; }, { passive: true });
  el.card.addEventListener('touchend', (e) => {
    if (touchY == null || el.card.dataset.mode !== 'result') return;
    const dy = e.changedTouches[0].clientY - touchY;
    touchY = null;
    const expanded = el.card.classList.contains('expanded');
    if (dy < -40 && !expanded) toggleExpanded(true);
    else if (dy > 50 && expanded && el.card.scrollTop <= 0) toggleExpanded(false);
  }, { passive: true });
  el.altsList.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-idx]');
    if (!b) return;
    const sp = S.data.labels.species[Number(b.dataset.idx)];
    if (!S.paused) setPaused(true);
    showSpecies(sp, Number(b.dataset.p), 'manual', null, 'manual');
  });
  el.thumb.addEventListener('error', () => { el.thumb.hidden = true; });
  el.resumeBtn.addEventListener('click', () => {
    toggleExpanded(false);
    if (S.paused) setPaused(false);
  });

  // Réglages
  const openSettings = () => {
    fillSettings();
    fetchJSON(MODEL_DIR + 'selftest.json').then((t) => {
      if (!t?.n || t.top1 == null) return;
      const fr = (x) => Number(x).toLocaleString('fr-FR', { maximumFractionDigits: 1 });
      setText(el.selftestText, `Auto-évaluation sur ${t.n} photos de Wikipédia : la bonne espèce est proposée en premier dans ${fr(t.top1)} % des cas, et parmi les 3 premières dans ${fr(t.top3)} % des cas.`);
      el.selftestText.hidden = false;
    }).catch(() => {});
    if (!el.settings.open) el.settings.showModal();
  };
  el.settingsBtn.addEventListener('click', openSettings);
  el.statusPill.addEventListener('click', openSettings);
  el.settings.addEventListener('click', (e) => { if (e.target === el.settings) el.settings.close(); });
  el.settings.addEventListener('change', (e) => {
    if (e.target.name !== 'engine') return;
    S.enginePref = e.target.value;
    localStorage.setItem('sylva.engine', S.enginePref);
    S.engineRetries = 0;
    if (S.data) startEngine().then(fillSettings);
    toast('Changement de moteur…');
  });
  el.plantnetSave.addEventListener('click', () => {
    S.plantnet?.setKey(el.plantnetKey.value);
    S.plantnetResults = null;
    S.plantnetFor = null;
    fillPlantNetInfo();
    toast(S.plantnet?.enabled ? 'Clé Pl@ntNet enregistrée.' : 'Avis Pl@ntNet désactivé.');
  });
  el.clearCache.addEventListener('click', async () => {
    if (!confirm('Supprimer le modèle téléchargé ? Il sera retéléchargé au prochain lancement.')) return;
    await clearModelCache();
    localStorage.removeItem('sylva.pendingBackend');
    location.reload();
  });

  // Économie d'énergie : la caméra s'arrête quand l'app passe en arrière-plan.
  document.addEventListener('visibilitychange', async () => {
    if (!S.camera || !S.running) return;
    if (document.hidden) {
      S.camera.stop();
      return;
    }
    try {
      S.lastAnalysis = 0;
      await S.camera.start();
      S.camera.setZoom(S.zoomLevels[S.zoomIdx]);
      if (S.paused) el.video.pause();
      S.recognizer?.reset();
    } catch (e) {
      showIntroError(cameraError(e));
    }
  });
  window.addEventListener('pagehide', () => S.camera?.stop());
  window.addEventListener('online', () => { if (S.shown) renderDescription(S.shown.sp); });
}
