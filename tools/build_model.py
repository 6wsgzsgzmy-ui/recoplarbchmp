#!/usr/bin/env python3
"""
Construit le modèle de reconnaissance utilisé par Sylva dans le navigateur.

Étapes :
  1. charge un modèle « BioCLIP-like » (OpenCLIP) depuis Hugging Face ;
  2. exporte l'encodeur d'images en ONNX puis produit trois variantes :
       - vision_q8   : poids quantifiés en 8 bits, calcul en 32 bits (moteur CPU / WebAssembly, ~99 Mo)
       - vision_fp16 : demi-précision (moteur GPU / WebGPU avec « shader-f16 », ~173 Mo)
       - vision_w16  : poids 16 bits, calcul 32 bits (moteur GPU sans « shader-f16 », ~173 Mo)
  3. calcule les « empreintes texte » de chaque espèce de data/species.csv ;
  4. écrit le tout (découpé en morceaux) dans le dossier de sortie.

Usage :
  python tools/build_model.py --out build/model
  python tools/build_model.py --random-weights --limit 40 --out /tmp/test   # test hors ligne
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT_VERSION = "2"

DEFAULT_MODEL = "hf-hub:imageomics/biocap"
FALLBACK_MODEL = "hf-hub:imageomics/bioclip"

# Gabarits de phrases (format d'entraînement de BioCLIP : « a photo of <taxonomie> with common name <nom> »).
TEMPLATES = [
    "a photo of {}.",
    "a close-up photo of {}.",
    "a bright photo of {}.",
    "a cropped photo of {}.",
    "a good photo of {}.",
]

# Classes « pas une plante » : permettent à l'app de dire « rien à identifier »
# plutôt que d'inventer un nom quand on vise autre chose.
NEGATIVES = [
    ("personne", "Une personne", [
        "a photo of a person.", "a photo of a human face.", "a selfie of a person.",
        "a photo of Animalia Chordata Mammalia Primates Hominidae Homo sapiens with common name human.",
    ]),
    ("chat", "Un chat", [
        "a photo of a cat.",
        "a photo of Animalia Chordata Mammalia Carnivora Felidae Felis catus with common name domestic cat.",
    ]),
    ("chien", "Un chien", [
        "a photo of a dog.",
        "a photo of Animalia Chordata Mammalia Carnivora Canidae Canis familiaris with common name domestic dog.",
    ]),
    ("oiseau", "Un oiseau", ["a photo of a bird.", "a photo of Animalia Chordata Aves."]),
    ("insecte", "Un insecte", ["a photo of an insect.", "a photo of Animalia Arthropoda Insecta."]),
    ("batiment", "Un bâtiment", ["a photo of a building.", "a photo of a house facade.", "a photo of a brick wall."]),
    ("interieur", "Un intérieur", [
        "a photo of a room interior.", "a photo of furniture.", "a photo of a table.", "a photo of a tiled floor.",
    ]),
    ("vehicule", "Un véhicule", ["a photo of a car.", "a photo of a road.", "a photo of a bicycle."]),
    ("ecran", "Un écran ou du texte", [
        "a photo of a computer screen.", "a photo of a smartphone.", "a photo of a printed page with text.",
        "a photo of a book.",
    ]),
    ("ciel", "Le ciel", ["a photo of the sky.", "a photo of clouds."]),
    ("repas", "De la nourriture", ["a photo of food on a plate.", "a photo of a meal."]),
    ("objet", "Un objet", ["a photo of an object.", "a photo of clothes.", "a photo of a bottle.", "a photo of a toy."]),
    ("flou", "Image floue ou sombre", ["a blurry photo.", "a very dark photo.", "a photo of nothing."]),
]

CATEGORIES = {"arbre", "arbuste", "fleur", "plante", "champignon", "lichen"}
TOXICITY = {"", "irritant", "toxique", "mortel"}


def log(msg: str) -> None:
    print(f"[build_model] {msg}", flush=True)


# --------------------------------------------------------------------------- données

def read_taxonomy(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return {r["famille"].strip(): r for r in rows}


def read_species(path: Path, taxonomy: dict) -> list[dict]:
    out, seen = [], set()
    with path.open(encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter=";"), start=2):
            sci = (r.get("nom_scientifique") or "").strip()
            if not sci or sci.startswith("#"):
                continue
            cat = (r.get("categorie") or "").strip().lower()
            fam = (r.get("famille") or "").strip()
            tox = (r.get("toxicite") or "").strip().lower()
            if cat not in CATEGORIES:
                raise SystemExit(f"species.csv ligne {i} : catégorie inconnue « {cat} »")
            if fam not in taxonomy:
                raise SystemExit(f"species.csv ligne {i} : famille « {fam} » absente de taxonomy.csv")
            if tox not in TOXICITY:
                raise SystemExit(f"species.csv ligne {i} : toxicité inconnue « {tox} »")
            if sci in seen:
                raise SystemExit(f"species.csv ligne {i} : « {sci} » est en double")
            seen.add(sci)
            out.append({
                "sci": sci,
                "fr": (r.get("nom_francais") or "").strip() or sci,
                "en": (r.get("nom_anglais") or "").strip(),
                "cat": cat,
                "fam": fam,
                "famFr": (taxonomy[fam].get("famille_fr") or fam).strip(),
                "tox": tox,
                "note": (r.get("note") or "").strip(),
            })
    return out


def clean_binomial(sci: str) -> list[str]:
    """« Platanus × hispanica » -> ['Platanus', 'hispanica'] ; « Rosa » -> ['Rosa']."""
    parts = [p for p in sci.replace("×", " ").split() if p.lower() != "x"]
    return parts[:2]


def label_text(sp: dict, taxonomy: dict) -> str:
    t = taxonomy[sp["fam"]]
    words = [t["regne"], t["embranchement"], t["classe"], t["ordre"], sp["fam"], *clean_binomial(sp["sci"])]
    text = " ".join(w.strip() for w in words if w and w.strip())
    if sp["en"]:
        text += f" with common name {sp['en']}"
    return text


# --------------------------------------------------------------------------- modèle

def load_model(model_id: str, random_weights: bool):
    import open_clip
    import torch

    torch.set_grad_enabled(False)
    if random_weights:
        log("ATTENTION : poids aléatoires (mode test), les prédictions n'auront aucun sens")
        torch.manual_seed(0)
        model = open_clip.create_model("ViT-B-16-quickgelu", pretrained=None)
        tokenizer = open_clip.get_tokenizer("ViT-B-16-quickgelu")
        used = "random:ViT-B-16-quickgelu"
    else:
        try:
            model, _, _ = open_clip.create_model_and_transforms(model_id)
            tokenizer = open_clip.get_tokenizer(model_id)
            used = model_id
        except Exception as exc:  # dépôt indisponible, renommé…
            if model_id == FALLBACK_MODEL:
                raise
            log(f"Impossible de charger {model_id} ({exc!r}) -> repli sur {FALLBACK_MODEL}")
            model, _, _ = open_clip.create_model_and_transforms(FALLBACK_MODEL)
            tokenizer = open_clip.get_tokenizer(FALLBACK_MODEL)
            used = FALLBACK_MODEL
    model.eval()
    cfg = getattr(model.visual, "preprocess_cfg", {}) or {}
    mean = list(cfg.get("mean", (0.48145466, 0.4578275, 0.40821073)))
    std = list(cfg.get("std", (0.26862954, 0.26130258, 0.27577711)))
    size = cfg.get("size", 224)
    if isinstance(size, (list, tuple)):
        size = size[0]
    return model, tokenizer, used, mean, std, int(size)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def export_vision(model, work: Path, size: int) -> tuple[Path, np.ndarray, np.ndarray]:
    import torch

    class Vision(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m.encode_image(pixel_values)

    wrapper = Vision(model).eval()
    fp32 = work / "vision_fp32.onnx"
    log("export ONNX de l'encodeur d'images…")
    t0 = time.time()
    torch.onnx.export(
        wrapper, (torch.randn(1, 3, size, size),), str(fp32),
        input_names=["pixel_values"], output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    log(f"  fait en {time.time() - t0:.1f} s ({fp32.stat().st_size / 1e6:.1f} Mo)")

    # Images de contrôle : bruit + dégradés, normalisées comme de vraies photos.
    rng = np.random.default_rng(0)
    probe = rng.normal(0, 1, (4, 3, size, size)).astype(np.float32)
    probe[2] = np.linspace(-1.8, 2.1, size, dtype=np.float32)[None, None, :]
    probe[3] = np.linspace(2.0, -1.5, size, dtype=np.float32)[None, :, None]
    with torch.no_grad():
        ref = wrapper(torch.from_numpy(probe)).numpy()
    return fp32, probe, ref


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosinus minimal entre deux lots d'empreintes ; 0 si une sortie n'est pas finie (NaN, infini)."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    return float(cosine_rows(a, b).min())


def make_variants(fp32: Path, work: Path, probe: np.ndarray, ref: np.ndarray, skip_fp16: bool) -> dict:
    import logging

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    ort.set_default_logger_severity(3)

    def run(path: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return sess.run(None, {"pixel_values": probe})[0].astype(np.float32)

    out32 = run(fp32)
    c = fidelity(out32, ref)
    log(f"  contrôle ONNX fp32 vs PyTorch : cosinus min = {c:.6f}")
    if c < 0.999:
        raise SystemExit("L'export ONNX ne reproduit pas le modèle PyTorch.")

    variants = {}

    # Poids stockés en 16 bits mais calculs en 32 bits : exact, pour les GPU sans « shader-f16 ».
    w16 = work / "vision_w16.onnx"
    log("variante w16 (poids 16 bits, calcul 32 bits)…")
    make_w16(fp32, w16)
    cw = fidelity(run(w16), out32)
    log(f"  w16 : {w16.stat().st_size / 1e6:.1f} Mo, cosinus min vs fp32 = {cw:.5f}")
    if cw < 0.999:
        raise SystemExit("La variante w16 dégrade trop le modèle.")

    # CPU : quantification des POIDS seuls en 8 bits (blocs de 32) ; les activations restent en 32 bits.
    # La quantification dynamique classique (activations en 8 bits) abîme trop les modèles ViT/CLIP.
    q8 = work / "vision_q8.onnx"
    log("quantification des poids en 8 bits (MatMulNBits)…")
    quantizer = MatMulNBitsQuantizer(onnx.load(str(fp32)), bits=8, block_size=32, is_symmetric=True,
                                     op_types_to_quantize=("MatMul",))
    quantizer.process()
    quantizer.model.save_model_to_file(str(q8), use_external_data_format=False)
    cq = fidelity(run(q8), out32)
    log(f"  q8 : {q8.stat().st_size / 1e6:.1f} Mo, cosinus min vs fp32 = {cq:.5f}")
    if cq < 0.99:
        log("  q8 trop imprécis : le moteur CPU utilisera la variante w16 (exacte, plus lourde)")
        shutil.copyfile(w16, q8)
        cq = cw
    variants["q8"] = {"path": q8, "cos_vs_fp32": round(cq, 5)}

    if not skip_fp16:
        from onnxruntime.transformers.float16 import convert_float_to_float16

        fp16 = work / "vision_fp16.onnx"
        log("conversion en demi-précision (fp16)…")
        try:
            m16 = convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True)
            onnx.save(m16, str(fp16))
            ch = fidelity(run(fp16), out32)
            log(f"  fp16 : {fp16.stat().st_size / 1e6:.1f} Mo, cosinus min vs fp32 = {ch:.5f}")
            if ch >= 0.99:
                variants["fp16"] = {"path": fp16, "cos_vs_fp32": round(ch, 5)}
            else:
                log("  fp16 trop imprécis : variante ignorée, les GPU utiliseront w16")
        except Exception as exc:  # non bloquant : les GPU utiliseront w16
            log(f"  fp16 indisponible ({exc!r}) : les GPU utiliseront w16")
        variants["w16"] = {"path": w16, "cos_vs_fp32": round(cw, 5)}
    return variants


def make_w16(src: Path, dst: Path, min_elems: int = 1024) -> None:
    """Remplace chaque grand poids float32 par sa version float16 suivie d'un Cast vers float32.
    ONNX Runtime replie ces Cast au chargement : le calcul se fait ensuite entièrement en float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    casts, keep, converted = [], [], []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems:
            half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "__w16")
            converted.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            keep.append(init)
    del graph.initializer[:]
    graph.initializer.extend(keep + converted)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))


def split_file(src: Path, out_dir: Path, stem: str, part_mb: int) -> dict:
    size = src.stat().st_size
    h = hashlib.sha256()
    parts, chunk = [], part_mb * 1024 * 1024
    with src.open("rb") as f:
        i = 0
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
            name = f"{stem}.part{i:02d}.bin"
            (out_dir / name).write_bytes(buf)
            parts.append({"file": name, "bytes": len(buf)})
            i += 1
    return {"bytes": size, "sha256": h.hexdigest(), "parts": parts}


def encode_texts(model, tokenizer, texts: list[str], batch: int = 128) -> np.ndarray:
    import torch

    feats = []
    for i in range(0, len(texts), batch):
        tok = tokenizer(texts[i:i + batch])
        with torch.no_grad():
            emb = model.encode_text(tok).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb.cpu().numpy())
        done = min(i + batch, len(texts))
        if done == len(texts) or (i // batch) % 10 == 0:
            log(f"  textes encodés : {done}/{len(texts)}")
    return np.concatenate(feats, axis=0)


def average_groups(emb: np.ndarray, group_sizes: list[int]) -> np.ndarray:
    rows, k = [], 0
    for n in group_sizes:
        v = emb[k:k + n].mean(axis=0)
        rows.append(v / np.linalg.norm(v))
        k += n
    return np.stack(rows).astype(np.float32)


def sanity_check_text(species: list[dict], emb: np.ndarray) -> list[str]:
    """Vérifie que des espèces proches sont proches dans l'espace texte (détecte un mauvais modèle)."""
    idx = {s["sci"]: i for i, s in enumerate(species)}
    trios = [
        ("Amanita phalloides", "Amanita virosa", "Quercus robur"),
        ("Quercus robur", "Quercus petraea", "Amanita muscaria"),
        ("Boletus edulis", "Boletus aereus", "Bellis perennis"),
        ("Pinus sylvestris", "Pinus nigra", "Taraxacum officinale"),
    ]
    warnings = []
    for a, b, c in trios:
        if a in idx and b in idx and c in idx:
            sab = float(emb[idx[a]] @ emb[idx[b]])
            sac = float(emb[idx[a]] @ emb[idx[c]])
            ok = sab > sac
            log(f"  contrôle sémantique : sim({a}, {b}) = {sab:.3f} {'>' if ok else '<='} sim({a}, {c}) = {sac:.3f}")
            if not ok:
                warnings.append(f"{a}/{b}/{c}")
    return warnings


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("MODEL_ID") or DEFAULT_MODEL,
                    help="identifiant OpenCLIP (défaut : %(default)s)")
    ap.add_argument("--species", default=str(ROOT / "data" / "species.csv"))
    ap.add_argument("--taxonomy", default=str(ROOT / "data" / "taxonomy.csv"))
    ap.add_argument("--out", default=str(ROOT / "build" / "model"))
    ap.add_argument("--work", default=str(ROOT / "build" / "work"), help="fichiers intermédiaires (non publiés)")
    ap.add_argument("--part-mb", type=int, default=40, help="taille des morceaux publiés (Mo)")
    ap.add_argument("--skip-fp16", action="store_true")
    ap.add_argument("--random-weights", action="store_true", help="test hors ligne, sans télécharger le modèle")
    ap.add_argument("--limit", type=int, default=0, help="ne garder que N espèces (tests)")
    args = ap.parse_args()

    model_id = args.model if args.model.startswith(("hf-hub:", "random")) else f"hf-hub:{args.model}"
    out, work = Path(args.out), Path(args.work)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)

    taxonomy = read_taxonomy(Path(args.taxonomy))
    species = read_species(Path(args.species), taxonomy)
    if args.limit:
        species = species[: args.limit]
    log(f"{len(species)} espèces, {len(NEGATIVES)} classes « pas une plante »")

    model, tokenizer, used, mean, std, size = load_model(model_id, args.random_weights)
    logit_scale = float(model.logit_scale.exp().item())
    log(f"modèle : {used} | entrée {size}px | échelle logit {logit_scale:.2f}")

    fp32, probe, ref = export_vision(model, work, size)
    variants = make_variants(fp32, work, probe, ref, args.skip_fp16)

    meta_variants = {}
    for name, v in variants.items():
        info = split_file(v["path"], out, f"vision_{name}", args.part_mb)
        info["cos_vs_fp32"] = v["cos_vs_fp32"]
        meta_variants[name] = info
        log(f"  {name} découpé en {len(info['parts'])} morceaux")

    log("encodage des noms d'espèces…")
    texts, groups = [], []
    for sp in species:
        lt = label_text(sp, taxonomy)
        texts += [t.format(lt) for t in TEMPLATES]
        groups.append(len(TEMPLATES))
    for _, _, prompts in NEGATIVES:
        texts += prompts
        groups.append(len(prompts))
    t0 = time.time()
    emb = average_groups(encode_texts(model, tokenizer, texts), groups)
    log(f"  {emb.shape[0]} empreintes calculées en {time.time() - t0:.1f} s")
    warnings = [] if args.random_weights else sanity_check_text(species, emb)
    if warnings:
        log("ATTENTION : contrôle sémantique en échec pour " + ", ".join(warnings))

    emb.astype("<f2").tofile(out / "text_embeds.f16")
    labels = {
        "species": [{k: sp[k] for k in ("sci", "fr", "cat", "fam", "famFr", "tox", "note")} for sp in species],
        "negatives": [{"id": nid, "fr": fr} for nid, fr, _ in NEGATIVES],
    }
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    h = hashlib.sha256()
    h.update(used.encode())
    h.update(BUILD_SCRIPT_VERSION.encode())
    h.update(Path(args.species).read_bytes())
    h.update(Path(args.taxonomy).read_bytes())
    h.update(str(len(species)).encode())
    for v in meta_variants.values():
        h.update(v["sha256"].encode())
    meta = {
        "version": h.hexdigest()[:12],
        "model": used,
        "randomWeights": bool(args.random_weights),
        "imageSize": size,
        "mean": [round(x, 8) for x in mean],
        "std": [round(x, 8) for x in std],
        "embedDim": int(emb.shape[1]),
        "logitScale": round(logit_scale, 4),
        "nSpecies": len(species),
        "nNegatives": len(NEGATIVES),
        "templates": TEMPLATES,
        "variants": meta_variants,
        "semanticWarnings": warnings,
        "builtAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(p.stat().st_size for p in out.iterdir())
    log(f"terminé : {out} ({total / 1e6:.1f} Mo), version {meta['version']}")


if __name__ == "__main__":
    main()
