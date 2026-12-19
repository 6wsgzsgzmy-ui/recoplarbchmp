// Comparaison de l'empreinte de l'image avec celles des ~900 espèces,
// lissage dans le temps (le résultat ne « saute » pas d'une image à l'autre) et décision.

export const TUNING = {
  smoothingSeconds: 0.7,   // constante de temps du lissage
  noneEnter: 0.6,          // probabilité « pas une plante » pour afficher « rien à identifier »
  noneExit: 0.45,
  sure: 0.45,              // probabilité (parmi les espèces) pour une identification affirmée
  likely: 0.2,             // en dessous : « peut-être »
  genus: 0.5,              // si l'espèce est incertaine mais le genre probable
  switchRatio: 1.25,       // une nouvelle espèce doit dépasser l'actuelle de 25 % pour la remplacer
  alternatives: 3,
};

export class Recognizer {
  constructor(meta, labels, textEmb) {
    this.dim = meta.embedDim;
    this.scale = meta.logitScale;
    this.species = labels.species;
    this.negatives = labels.negatives;
    this.nSp = labels.species.length;
    this.n = this.nSp + labels.negatives.length;
    this.text = textEmb;
    this.genusOf = this.species.map((s) => s.sci.split(/\s+/)[0]);
    this.genusMembers = new Map();
    this.genusOf.forEach((g, i) => {
      if (!this.genusMembers.has(g)) this.genusMembers.set(g, []);
      this.genusMembers.get(g).push(i);
    });
    this.reset();
  }

  reset() {
    this.p = null;
    this.lastT = 0;
    this.current = -1;
    this.isNone = false;
  }

  /** Probabilités instantanées pour une empreinte d'image. */
  instant(emb) {
    const { dim, n, text, scale } = this;
    let norm = 0;
    for (let d = 0; d < dim; d++) norm += emb[d] * emb[d];
    norm = Math.sqrt(norm) || 1;
    const logits = new Float32Array(n);
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      let s = 0;
      const off = i * dim;
      for (let d = 0; d < dim; d++) s += text[off + d] * emb[d];
      const l = (scale * s) / norm;
      logits[i] = l;
      if (l > max) max = l;
    }
    let sum = 0;
    for (let i = 0; i < n; i++) {
      logits[i] = Math.exp(logits[i] - max);
      sum += logits[i];
    }
    for (let i = 0; i < n; i++) logits[i] /= sum;
    return logits;
  }

  /** Intègre une nouvelle image (t en ms) et renvoie la décision courante. */
  update(emb, t) {
    const p = this.instant(emb);
    if (!this.p) {
      this.p = p;
    } else {
      const dt = Math.max(0.016, (t - this.lastT) / 1000);
      const a = 1 - Math.exp(-dt / TUNING.smoothingSeconds);
      for (let i = 0; i < this.n; i++) this.p[i] += a * (p[i] - this.p[i]);
    }
    this.lastT = t;
    return this.decide();
  }

  decide() {
    const p = this.p;
    const { nSp, n } = this;
    let negMass = 0;
    let negBest = nSp;
    for (let i = nSp; i < n; i++) {
      negMass += p[i];
      if (p[i] > p[negBest]) negBest = i;
    }
    const spMass = Math.max(1e-6, 1 - negMass);

    // Meilleures espèces (sélection partielle).
    const K = TUNING.alternatives + 1;
    const top = [];
    for (let i = 0; i < nSp; i++) {
      const v = p[i];
      if (top.length < K || v > top[top.length - 1].raw) {
        top.push({ idx: i, raw: v });
        top.sort((a, b) => b.raw - a.raw);
        if (top.length > K) top.pop();
      }
    }
    for (const t of top) t.p = t.raw / spMass;

    // Hystérésis : on garde l'espèce affichée tant qu'elle reste dans la course.
    let main = top[0];
    if (this.current >= 0 && this.current !== main.idx) {
      const cur = p[this.current] / spMass;
      if (main.p < cur * TUNING.switchRatio) main = { idx: this.current, raw: p[this.current], p: cur };
    }
    this.current = main.idx;
    const others = top.filter((t) => t.idx !== main.idx).slice(0, TUNING.alternatives);

    const genus = this.genusOf[main.idx];
    const members = this.genusMembers.get(genus);
    let genusMass = 0;
    for (const i of members) genusMass += p[i];
    genusMass /= spMass;

    this.isNone = this.isNone ? negMass > TUNING.noneExit : negMass > TUNING.noneEnter;
    let state;
    if (this.isNone) state = 'none';
    else if (main.p >= TUNING.sure) state = 'sure';
    else if (main.p >= TUNING.likely) state = 'likely';
    else if (members.length > 1 && genusMass >= TUNING.genus) state = 'genus';
    else state = 'uncertain';

    return {
      state,
      main: { ...main, species: this.species[main.idx] },
      others: others.map((o) => ({ ...o, species: this.species[o.idx] })),
      genus,
      genusMass,
      genusSize: members.length,
      negMass,
      seen: this.negatives[negBest - nSp],
    };
  }
}
