#!/usr/bin/env python3
"""
Récupère sur Wikipédia (en français) une brève description et une vignette pour chaque espèce,
pour que l'app les affiche instantanément, même hors connexion.

Les textes viennent de Wikipédia (licence CC BY-SA 4.0) : l'app affiche toujours le lien vers l'article.

Usage : python tools/fetch_descriptions.py --out build/model/descriptions.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://fr.wikipedia.org/w/api.php"
REPO = os.environ.get("GITHUB_REPOSITORY", "local")
USER_AGENT = f"Sylva/1.0 (https://github.com/{REPO}; app libre de reconnaissance de plantes) python-urllib"
BATCH = 20  # maximum de résumés par requête pour l'API TextExtracts


def log(msg: str) -> None:
    print(f"[descriptions] {msg}", flush=True)


def api_query(titles: list[str], retries: int = 3) -> dict:
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "prop": "extracts|pageimages|info|pageprops",
        "exintro": "1", "explaintext": "1", "exlimit": "max",
        "piprop": "thumbnail", "pithumbsize": "480", "pilimit": "max",
        "inprop": "url", "ppprop": "disambiguation", "redirects": "1",
        "titles": "|".join(titles),
    }
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            wait = 2 ** attempt
            log(f"  requête échouée ({exc!r}), nouvel essai dans {wait} s")
            time.sleep(wait)
    return {}


def shorten(text: str, target: int = 320, hard_max: int = 460) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    # Retire les transcriptions phonétiques et prononciations entre parenthèses.
    text = re.sub(r"\s*\((?:[^()]*?(?:prononc|API|\/)[^()]*?)\)", "", text)
    sentences = re.split(r"(?<=[.!?…])\s+(?=[A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇŒ«\"])", text)
    out = ""
    for s in sentences:
        if not out:
            out = s
        elif len(out) + 1 + len(s) <= target:
            out += " " + s
        else:
            break
    if len(out) > hard_max:
        cut = out.rfind(" ", 0, hard_max - 1)
        out = out[: cut if cut > 0 else hard_max - 1].rstrip(",;: ") + "…"
    return out


def resolve(data: dict, titles: list[str]) -> dict:
    q = data.get("query") or {}
    normalized = {n["from"]: n["to"] for n in q.get("normalized", [])}
    redirects = {n["from"]: n["to"] for n in q.get("redirects", [])}
    pages = {p.get("title"): p for p in q.get("pages", [])}
    found = {}
    for t in titles:
        cur = normalized.get(t, t)
        for _ in range(5):
            if cur in redirects:
                cur = redirects[cur]
            else:
                break
        p = pages.get(cur)
        if not p or p.get("missing") or p.get("invalid"):
            continue
        if "disambiguation" in (p.get("pageprops") or {}):
            continue
        extract = shorten(p.get("extract", ""))
        if len(extract) < 40:
            continue
        found[t] = {
            "t": p.get("title"),
            "x": extract,
            "u": p.get("fullurl") or f"https://fr.wikipedia.org/wiki/{urllib.parse.quote(p.get('title', '').replace(' ', '_'))}",
            "i": (p.get("thumbnail") or {}).get("source"),
        }
    return found


def fetch_all(names: list[str]) -> dict:
    found = {}
    for i in range(0, len(names), BATCH):
        batch = names[i:i + BATCH]
        found.update(resolve(api_query(batch), batch))
        time.sleep(0.25)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--species", default=str(ROOT / "data" / "species.csv"))
    ap.add_argument("--out", default=str(ROOT / "build" / "model" / "descriptions.json"))
    args = ap.parse_args()

    with open(args.species, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if (r.get("nom_scientifique") or "").strip()]
    sci_names = [r["nom_scientifique"].strip() for r in rows]
    fr_by_sci = {r["nom_scientifique"].strip(): (r.get("nom_francais") or "").strip() for r in rows}

    def wiki_title(sci: str) -> str:
        return " ".join(p for p in sci.replace("×", " ").split() if p.lower() != "x")

    log(f"{len(sci_names)} espèces : recherche par nom scientifique…")
    by_title = fetch_all(sorted({wiki_title(s) for s in sci_names}))
    result = {s: by_title[wiki_title(s)] for s in sci_names if wiki_title(s) in by_title}

    missing = [s for s in sci_names if s not in result and fr_by_sci.get(s)]
    if missing:
        log(f"{len(missing)} sans article : nouvel essai avec le nom français…")
        fr_titles = {fr_by_sci[s]: s for s in missing}
        by_fr = fetch_all(list(fr_titles))
        for fr, s in fr_titles.items():
            if fr in by_fr:
                result[s] = by_fr[fr]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"{len(result)}/{len(sci_names)} descriptions enregistrées dans {out} ({out.stat().st_size / 1e3:.0f} ko)")
    if len(result) < len(sci_names) * 0.5:
        sys.exit("Moins de la moitié des descriptions ont été trouvées : Wikipédia est-il joignable ?")


if __name__ == "__main__":
    main()
