"""Score voice search: spoken Arabic description -> Whisper -> text search. Is the person in the top 5?

Usage: python -m eval.eval_voice_search

Recordings are listed in data/labels/voice_queries.yaml; each says which description in
text_queries.yaml it speaks (`text_id`), who spoke it, and whether it is synthetic (text-to-speech).
Reported separately for real and synthetic speech (synthetic is clean and much easier):
- CER: character error rate of the Arabic transcript vs the written description
  (after removing diacritics / punctuation and unifying letter forms; 0 = perfect)
- top-5 when searching with the transcript, next to top-5 with the typed description, so the
  difference is what speech recognition costs
"""
import json
import re
from collections import defaultdict

import numpy as np
import yaml

from eval.eval_stitching import track_gt
from eval.eval_text_search import correct_rank
from src import config
from src.models.clip import CLIP
from src.models.translate import Translator
from src.models.whisper import Whisper
from src.pipeline import db
from src.search.gallery import load_gallery
from src.search.text import to_prompt
from src.search.voice import read_wav

LABELS = config.ROOT / "data" / "labels"


def normalise_ar(text: str) -> str:
    """Compare Arabic letters only: no diacritics, tatweel or punctuation; one form of alef/ya/ta."""
    text = re.sub(r"[ً-ْٰـ]", "", text)
    text = re.sub("[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def cer(hyp: str, ref: str) -> float:
    """Character error rate: edit distance / reference length."""
    a, b = normalise_ar(hyp), normalise_ar(ref)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(b), 1)


def main() -> None:
    th = config.load("thresholds")
    k, template = th["search"]["top_k"], th["clip"]["prompt"]
    voice_file = LABELS / "voice_queries.yaml"
    recordings = (yaml.safe_load(voice_file.read_text(encoding="utf-8")) or {}).get("recordings") or []
    if not recordings:
        raise SystemExit(f"No recordings listed in {voice_file}. See the instructions at the top of that file.")
    texts = {q["id"]: q for q in yaml.safe_load((LABELS / "text_queries.yaml").read_text(encoding="utf-8"))["queries"]}

    cams = config.load("cameras")["cameras"]
    con = db.connect(config.project_path(th["pipeline"]["db_path"]))
    runs = dict(con.execute("SELECT camera_id, frames FROM runs").fetchall())
    gallery = load_gallery(con, "clip_vector")
    gt_maps = {c: track_gt(con, c, cams[c]["gt"], runs[c], th["eval"]["iou_threshold"]) for c in runs if c in cams}
    whisper = Whisper(th["whisper"]["model"], th["whisper"]["language"], th["whisper"]["min_rms"])
    translator, clip = Translator(th["translation"]["model"]), CLIP(th["clip"]["model"])

    rows = []
    for rec in recordings:
        q = texts[rec["text_id"]]
        transcript = whisper.transcribe(read_wav((config.ROOT / rec["file"]).read_bytes()))
        en_voice, en_typed = translator([transcript, q["ar"]])
        vecs = clip.embed_texts([to_prompt(en_voice, template), to_prompt(en_typed, template)])
        gt_map = gt_maps.get(q["camera"], {})
        rows.append({"file": rec["file"], "text_id": q["id"], "speaker": rec.get("speaker"),
                     "synthetic": bool(rec.get("synthetic")), "reference": q["ar"], "transcript": transcript,
                     "cer": round(cer(transcript, q["ar"]), 4), "en_from_voice": en_voice,
                     "rank_voice": correct_rank(gallery, vecs[0], q["camera"], q["person"], gt_map),
                     "rank_typed": correct_rank(gallery, vecs[1], q["camera"], q["person"], gt_map)})

    groups = defaultdict(list)
    for r in rows:
        groups["synthetic" if r["synthetic"] else "real"].append(r)
    result = {"per_recording": rows}
    for name, rs in groups.items():
        top = lambda key: round(sum(r[key] is not None and r[key] <= k for r in rs) / len(rs), 4)
        result[name] = {"recordings": len(rs), "mean_cer": round(float(np.mean([r["cer"] for r in rs])), 4),
                        f"top{k}_voice": top("rank_voice"), f"top{k}_typed": top("rank_typed")}
        print(f"{name} speech ({len(rs)} recordings): mean CER {result[name]['mean_cer']:.1%}   "
              f"top-{k} voice {result[name][f'top{k}_voice']:.1%}   typed {result[name][f'top{k}_typed']:.1%}")
    main_group = "real" if "real" in result else "synthetic"
    result["main_number"] = {f"top{k}_voice_{main_group}": result[main_group][f"top{k}_voice"]}
    for r in rows:
        print(f"  #{r['text_id']:>2} CER {r['cer']:.0%}  rank {r['rank_voice']} (typed {r['rank_typed']})  {r['transcript']}")
    out = config.ROOT / "eval" / "results" / "voice_search.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
