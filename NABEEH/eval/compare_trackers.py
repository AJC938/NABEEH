"""Compare tracker settings on the MOT17 cameras: fewer ID switches / higher IDF1 wins.

For each settings file: run the pipeline on every camera, score it, save
eval/results/tracking_mot17_<name>.json. Then print one comparison table (also saved as
eval/results/tracker_comparison.md), including results saved by earlier runs.

Usage: python -m eval.compare_trackers bytetrack_long botsort_reid
       python -m eval.compare_trackers --table-only
Note: this overwrites the database results for these cameras with the last tracker run.
"""
import argparse
import json

from src import config
from src.pipeline.run import process_camera
from eval.eval_tracking import evaluate

RESULTS = config.ROOT / "eval" / "results"


def run_variant(name: str) -> None:
    """Process all cameras with config/trackers/<name>.yaml and score them."""
    cams = config.load("cameras").get("cameras", {})
    for camera_id, cam in cams.items():
        process_camera(camera_id, cam["source"], cam.get("start_time", 0.0), overlay=False,
                       tracker_cfg=f"config/trackers/{name}.yaml", stitch=False)
    evaluate(tag=name, ids="raw")  # compares trackers alone, without ReID reconnection


def table() -> str:
    """Markdown table of every saved tracking_mot17_<name>.json."""
    lines = ["| Tracker | IDF1 | MOTA | ID switches | Recall | Precision | Person tracks "
             "| Short (<0.5 s) | Speed (fps) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for path in sorted(RESULTS.glob("tracking_mot17_*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        m = r["metrics"]["OVERALL"]
        runs = r["runs"].values()
        tracks = sum(x.get("person_tracks", 0) for x in runs)
        short = sum(x.get("short_person_tracks", 0) for x in runs)
        fps = sum(x["frames"] for x in runs) / sum(x["frames"] / x["processing_fps"] for x in runs)
        lines.append(f"| {path.stem.removeprefix('tracking_mot17_')} | {m['idf1']:.1%} | {m['mota']:.1%} "
                     f"| {m['num_switches']} | {m['recall']:.1%} | {m['precision']:.1%} "
                     f"| {tracks} | {short} | {fps:.2f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trackers", nargs="*", help="names of files in config/trackers/ (without .yaml)")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()
    if not args.table_only:
        for name in args.trackers:
            run_variant(name)
    md = table()
    (RESULTS / "tracker_comparison.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
