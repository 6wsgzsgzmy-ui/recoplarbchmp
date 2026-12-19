#!/usr/bin/env python3
"""
Assemble le site statique publié sur GitHub Pages :
  web/            -> racine du site
  build/model/    -> model/
  onnxruntime-web -> vendor/ort/

Usage : python tools/assemble_site.py --model-dir build/model --out _site --build-id abc123
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Fichiers d'ONNX Runtime Web réellement utilisés par l'app (CPU/WebAssembly et GPU/WebGPU).
ORT_FILES = [
    "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
    "ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm",
]
MODEL_PATTERNS = ["meta.json", "labels.json", "text_embeds.f16", "descriptions.json", "selftest.json", "*.part*.bin"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(ROOT / "build" / "model"))
    ap.add_argument("--ort-dir", default=str(ROOT / "node_modules" / "onnxruntime-web" / "dist"))
    ap.add_argument("--out", default=str(ROOT / "_site"))
    ap.add_argument("--build-id", default=time.strftime("%Y%m%d%H%M%S"))
    args = ap.parse_args()

    out, model_dir, ort_dir = Path(args.out), Path(args.model_dir), Path(args.ort_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out)

    (out / "model").mkdir()
    copied = 0
    for pattern in MODEL_PATTERNS:
        for f in sorted(model_dir.glob(pattern)):
            shutil.copy2(f, out / "model" / f.name)
            copied += 1
    if not (out / "model" / "meta.json").exists():
        raise SystemExit(f"Modèle introuvable dans {model_dir} : lancez d'abord tools/build_model.py")

    (out / "vendor" / "ort").mkdir(parents=True)
    for name in ORT_FILES:
        src = ort_dir / name
        if not src.exists():
            raise SystemExit(f"{src} introuvable : lancez d'abord « npm ci »")
        shutil.copy2(src, out / "vendor" / "ort" / name)

    sw = out / "sw.js"
    sw.write_text(sw.read_text(encoding="utf-8").replace("__BUILD_ID__", args.build_id), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"[assemble] site prêt dans {out} : {copied} fichiers de modèle, {total / 1e6:.0f} Mo au total "
          f"(build {args.build_id})")


if __name__ == "__main__":
    main()
