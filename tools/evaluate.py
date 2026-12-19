#!/usr/bin/env python3
"""
Auto-évaluation indicative : fait reconnaître au modèle les photos principales des articles
Wikipédia de la liste d'espèces et mesure la précision (top-1, top-3, top-5).

Le résultat est écrit dans build/model/selftest.json et affiché dans l'écran « À propos » de l'app.
Les photos de Wikipédia ne sont pas toujours représentatives (cartes, planches botaniques) :
c'est une mesure d'ordre de grandeur, pas une garantie.

Usage : python tools/evaluate.py --model-dir build/model --work build/work
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("GITHUB_REPOSITORY", "local")
USER_AGENT = f"Sylva/1.0 (https://github.com/{REPO}; auto-évaluation) python-urllib"


def log(msg: str) -> None:
    print(f"[evaluate] {msg}", flush=True)


def preprocess(data: bytes, size: int, mean, std) -> np.ndarray:
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((size, size), Image.BICUBIC)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return x.transpose(2, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(ROOT / "build" / "model"))
    ap.add_argument("--work", default=str(ROOT / "build" / "work"))
    ap.add_argument("--variant", default="q8")
    ap.add_argument("--max", type=int, default=150)
    args = ap.parse_args()

    import onnxruntime as ort

    mdir = Path(args.model_dir)
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    labels = json.loads((mdir / "labels.json").read_text(encoding="utf-8"))
    desc = json.loads((mdir / "descriptions.json").read_text(encoding="utf-8"))
    species = labels["species"]
    n_sp = len(species)
    text = np.fromfile(mdir / "text_embeds.f16", dtype="<f2").astype(np.float32).reshape(-1, meta["embedDim"])

    # Échantillon équilibré entre catégories, reproductible.
    by_cat = defaultdict(list)
    for i, sp in enumerate(species):
        d = desc.get(sp["sci"])
        if d and d.get("i") and not d["i"].lower().endswith((".svg.png", ".gif")):
            by_cat[sp["cat"]].append(i)
    rng = random.Random(42)
    for v in by_cat.values():
        rng.shuffle(v)
    picks = []
    while len(picks) < args.max and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat] and len(picks) < args.max:
                picks.append(by_cat[cat].pop())
    log(f"{len(picks)} photos à tester")

    sess = ort.InferenceSession(str(Path(args.work) / f"vision_{args.variant}.onnx"),
                                providers=["CPUExecutionProvider"])
    stats = defaultdict(lambda: defaultdict(int))
    examples = []
    for k, idx in enumerate(picks):
        sp = species[idx]
        try:
            req = urllib.request.Request(desc[sp["sci"]]["i"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                x = preprocess(r.read(), meta["imageSize"], meta["mean"], meta["std"])
        except Exception as exc:
            log(f"  image ignorée ({sp['sci']}) : {exc!r}")
            continue
        emb = sess.run(None, {"pixel_values": x[None]})[0][0]
        emb = emb / np.linalg.norm(emb)
        logits = meta["logitScale"] * (text @ emb)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        order = np.argsort(-p[:n_sp])
        rank = int(np.where(order == idx)[0][0])
        neg = float(p[n_sp:].sum())
        for key in ("all", sp["cat"]):
            s = stats[key]
            s["n"] += 1
            s["top1"] += rank < 1
            s["top3"] += rank < 3
            s["top5"] += rank < 5
            s["neg"] += neg > 0.5
        if len(examples) < 25:
            examples.append({"attendu": sp["fr"], "predit": species[int(order[0])]["fr"],
                             "proba": round(float(p[order[0]]), 3), "rang": rank + 1})
        time.sleep(0.15)
        if (k + 1) % 25 == 0:
            a = stats["all"]
            log(f"  {k + 1}/{len(picks)} : top-1 {a['top1'] / a['n']:.0%}, top-5 {a['top5'] / a['n']:.0%}")

    if not stats["all"]["n"]:
        raise SystemExit("Aucune photo n'a pu être testée (descriptions ou réseau indisponibles).")

    def pct(s, key):
        return round(100 * s[key] / s["n"], 1) if s["n"] else None

    report = {
        "model": meta["model"], "variant": args.variant, "date": time.strftime("%Y-%m-%d"),
        "n": stats["all"]["n"],
        "top1": pct(stats["all"], "top1"), "top3": pct(stats["all"], "top3"), "top5": pct(stats["all"], "top5"),
        "rejetes": pct(stats["all"], "neg"),
        "parCategorie": {c: {"n": s["n"], "top1": pct(s, "top1"), "top5": pct(s, "top5")}
                         for c, s in sorted(stats.items()) if c != "all"},
        "exemples": examples,
    }
    (mdir / "selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"RÉSULTAT sur {report['n']} photos : top-1 {report['top1']} %, top-3 {report['top3']} %, "
        f"top-5 {report['top5']} %, rejetées à tort {report['rejetes']} %")
    for c, s in report["parCategorie"].items():
        log(f"  {c:<11} n={s['n']:<3} top-1 {s['top1']} %  top-5 {s['top5']} %")


if __name__ == "__main__":
    main()
