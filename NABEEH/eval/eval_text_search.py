"""Score Arabic text search against MOT17: is the described person in the top 5?

Usage: python -m eval.eval_text_search

Test set: data/labels/text_queries.yaml (Arabic descriptions of 36 randomly picked people, each
with a reference English wording). Gallery: every person the pipeline stored, all cameras
together, compared by CLIP vector. A result is correct if it covers the described person (same
track -> person mapping as the other evals).

Two runs:
- arabic    : Arabic -> translation -> CLIP (what the system does; main number)
- reference : the reference English -> CLIP (skips translation, so the difference between the
              two shows what translation costs)
Also: the rank of the correct person in the full list (top-5 hides "almost"), and the chance
level (5 / number of people).
"""
import json

import numpy as np
import yaml

from eval.eval_search import is_correct
from eval.eval_stitching import track_gt
from src import config
from src.models.clip import CLIP
from src.models.translate import Translator
from src.pipeline import db
from src.search.gallery import Gallery, load_gallery, rank
from src.search.text import to_prompt

LABELS = config.ROOT / "data" / "labels" / "text_queries.yaml"


def correct_rank(gallery: Gallery, vec: np.ndarray, cam: str, person: int, gt_map: dict) -> int | None:
    """1-based rank of the first correct person in the full ranking (None if not in the gallery)."""
    for i, m in enumerate(rank(gallery, vec, k=len(gallery.rows)), start=1):
        if is_correct(m, gallery, cam, person, gt_map):
            return i
    return None


def summary(ranks: list[int | None], k: int) -> dict:
    found = [r for r in ranks if r is not None]
    return {"top1": round(sum(r == 1 for r in found) / len(ranks), 4),
            f"top{k}": round(sum(r <= k for r in found) / len(ranks), 4),
            "median_rank": float(np.median(found)) if found else None}


def main() -> None:
    th = config.load("thresholds")
    k, template = th["search"]["top_k"], th["clip"]["prompt"]
    cams = config.load("cameras")["cameras"]
    con = db.connect(config.project_path(th["pipeline"]["db_path"]))
    runs = dict(con.execute("SELECT camera_id, frames FROM runs").fetchall())
    queries = yaml.safe_load(LABELS.read_text(encoding="utf-8"))["queries"]
    gallery = load_gallery(con, "clip_vector")
    if not gallery.rows:
        raise SystemExit("No CLIP vectors in the database. Re-process the videos: python -m src.pipeline.run all")
    people = len({(r[0], r[2]) for r in gallery.rows})
    gt_maps = {c: track_gt(con, c, cams[c]["gt"], runs[c], th["eval"]["iou_threshold"])
               for c in {q["camera"] for q in queries} if c in runs}

    clip = CLIP(th["clip"]["model"])
    translations = Translator(th["translation"]["model"])([q["ar"] for q in queries])
    vec_ar = clip.embed_texts([to_prompt(e, template) for e in translations])
    vec_ref = clip.embed_texts([to_prompt(q["en"], template) for q in queries])

    rows, searchable = [], []
    for q, en_mt, va, vr in zip(queries, translations, vec_ar, vec_ref):
        cam, person = q["camera"], q["person"]
        gt_map = gt_maps.get(cam, {})
        in_gallery = any(c == cam and gt_map.get(tid) == person for c, tid, *_ in gallery.rows)
        rows.append({"id": q["id"], "camera": cam, "person": person, "ar": q["ar"], "en_reference": q["en"],
                     "en_translated": en_mt, "in_gallery": in_gallery,
                     "rank_arabic": correct_rank(gallery, va, cam, person, gt_map),
                     "rank_reference": correct_rank(gallery, vr, cam, person, gt_map)})
        searchable.append(in_gallery)

    usable = [r for r in rows if r["in_gallery"]]
    res_ar = summary([r["rank_arabic"] for r in usable], k)
    res_ref = summary([r["rank_reference"] for r in usable], k)
    print(f"Text search on MOT17: {len(rows)} descriptions, {len(usable)} of the people are in the gallery "
          f"({people} people on {len(runs)} cameras; chance top-{k} = {k / people:.1%})")
    print(f"  Arabic -> translation -> CLIP : top-1 {res_ar['top1']:.1%}  top-{k} {res_ar[f'top{k}']:.1%}  "
          f"median rank {res_ar['median_rank']}")
    print(f"  reference English -> CLIP      : top-1 {res_ref['top1']:.1%}  top-{k} {res_ref[f'top{k}']:.1%}  "
          f"median rank {res_ref['median_rank']}")
    print("\n  id  cam    rank(ar) rank(en)  translation")
    for r in rows:
        print(f"  {r['id']:>2}  {r['camera']}  {str(r['rank_arabic']):>7}  {str(r['rank_reference']):>7}   "
              f"{r['en_translated']}")

    result = {"main_number": {f"top{k}_arabic": res_ar[f"top{k}"]},
              "arabic": res_ar, "reference_english": res_ref,
              "people_in_gallery": people, f"chance_top{k}": round(k / people, 4),
              "queries": len(rows), "queries_in_gallery": len(usable),
              "settings": {"clip": th["clip"]["model"], "prompt": template,
                           "translation": th["translation"]["model"]},
              "per_query": rows}
    out = config.ROOT / "eval" / "results" / "text_search_mot17.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
