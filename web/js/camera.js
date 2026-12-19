// Caméra arrière en continu + extraction de la zone visée (le viseur) pour l'analyse.
// Aucune photo n'est prise ni enregistrée : chaque image est analysée en mémoire puis oubliée.

export class Camera {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.track = null;
    this.zoom = 1;
    this.canvas = document.createElement('canvas');
    this.ctx = null;
    this.torchOn = false;
  }

  get ready() {
    return !!this.stream && this.video.readyState >= 2 && this.video.videoWidth > 0;
  }

  async start() {
    if (!window.isSecureContext) throw Object.assign(new Error('insecure'), { name: 'InsecureContext' });
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error('nocam'), { name: 'NotSupportedError' });
    this.stop();
    const tries = [
      { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
      { facingMode: 'environment' },
      true,
    ];
    let lastErr;
    for (const video of tries) {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video });
        break;
      } catch (e) {
        lastErr = e;
        if (e?.name === 'NotAllowedError' || e?.name === 'SecurityError') throw e;
      }
    }
    if (!this.stream) throw lastErr;
    this.track = this.stream.getVideoTracks()[0];
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.setAttribute('playsinline', '');
    try { await this.video.play(); } catch { /* lecture relancée au premier geste */ }
    await new Promise((resolve) => {
      if (this.video.videoWidth > 0) return resolve();
      const done = () => resolve();
      this.video.addEventListener('loadedmetadata', done, { once: true });
      setTimeout(done, 3000);
    });
    this.applyZoom();
  }

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.track = null;
    this.video.srcObject = null;
    this.torchOn = false;
  }

  get hasTorch() {
    try { return !!this.track?.getCapabilities?.().torch; } catch { return false; }
  }

  async setTorch(on) {
    if (!this.hasTorch) return false;
    await this.track.applyConstraints({ advanced: [{ torch: on }] });
    this.torchOn = on;
    return true;
  }

  setZoom(z) {
    this.zoom = z;
    this.applyZoom();
  }

  applyZoom() {
    this.video.style.transform = this.zoom === 1 ? '' : `scale(${this.zoom})`;
  }

  /**
   * Copie la zone du viseur (rect en pixels écran) dans une image carrée size x size.
   * La vidéo est affichée en « object-fit: cover » et agrandie de this.zoom autour du centre.
   */
  grab(size, rect) {
    if (!this.ready) return null;
    const v = this.video;
    const W = v.videoWidth;
    const H = v.videoHeight;
    const box = v.getBoundingClientRect(); // tient compte du zoom (transform)
    const vw = box.width / this.zoom;
    const vh = box.height / this.zoom;
    const scale = Math.max(vw / W, vh / H) * this.zoom;
    const cx = box.left + box.width / 2;
    const cy = box.top + box.height / 2;
    let sw = rect.width / scale;
    let sh = rect.height / scale;
    let sx = W / 2 + (rect.left - cx) / scale;
    let sy = H / 2 + (rect.top - cy) / scale;
    // Rester dans l'image source.
    sw = Math.min(sw, W);
    sh = Math.min(sh, H);
    sx = Math.min(Math.max(0, sx), W - sw);
    sy = Math.min(Math.max(0, sy), H - sh);

    if (this.canvas.width !== size) {
      this.canvas.width = size;
      this.canvas.height = size;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    }
    const ctx = this.ctx;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(v, sx, sy, sw, sh, 0, 0, size, size);
    this.lastSource = { sx, sy, sw, sh };
    return ctx.getImageData(0, 0, size, size);
  }

  /** Image JPEG de la zone visée (pour l'avis facultatif de Pl@ntNet), jamais enregistrée. */
  async snapshotBlob(maxSide = 1024) {
    if (!this.ready || !this.lastSource) return null;
    const { sx, sy, sw, sh } = this.lastSource;
    const side = Math.round(Math.min(maxSide, sw));
    const c = document.createElement('canvas');
    c.width = side;
    c.height = side;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.video, sx, sy, sw, sh, 0, 0, side, side);
    return new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.88));
  }
}

/** Convertit l'image RGBA en tenseur [3, S, S] normalisé ; renvoie aussi la luminosité moyenne. */
export function toTensor(imageData, mean, std) {
  const { data, width, height } = imageData;
  const N = width * height;
  const out = new Float32Array(3 * N);
  const m0 = mean[0] * 255, m1 = mean[1] * 255, m2 = mean[2] * 255;
  const s0 = 1 / (std[0] * 255), s1 = 1 / (std[1] * 255), s2 = 1 / (std[2] * 255);
  let lum = 0;
  for (let i = 0, p = 0; i < N; i++, p += 4) {
    const r = data[p], g = data[p + 1], b = data[p + 2];
    out[i] = (r - m0) * s0;
    out[i + N] = (g - m1) * s1;
    out[i + 2 * N] = (b - m2) * s2;
    lum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  return { tensor: out, luminance: lum / N / 255 };
}
