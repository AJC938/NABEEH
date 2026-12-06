"""Score the hazard-zone and unaccompanied-child alerts against MOT17 ground truth + child labels.

Usage: python -m eval.eval_child_alerts

The same Hazard and Unaccompanied code runs twice through the replay runner:
- ours: on our stored detections, with the child scorer deciding who is a child;
- truth: on the MOT17 ground-truth boxes (every annotated person, also hidden ones), with the hand
  labels deciding who is a child (data/labels/child_adult.yaml: children + children on bikes).
An alert of ours is correct when the truth has an alert of the same feature, zone and person
(our person matched to the MOT17 person they overlap most) that overlaps in time; otherwise it is a
false alarm (reported with what that person really was). A true alert with no correct alert of ours
is missed. Hazard zones are stand-ins (config/zones.yaml); the only children in these clips are
one girl with her mother and three children on bikes, all accompanied — so unaccompanied can only
show false alarms here. Staged clips (Phase 0) are needed for real numbers.
Nothing is written to data/tracks.db.
"""
import json

import yaml

from eval.eval_child import PERSON_LIKE, category, match_people
from eval.eval_density import memory_copy, truth_database
from src import config
from src.alerts.alerts import AlertManager, list_alerts
from src.features.hazard import Hazard
from src.features.runner import replay, steps
from src.features.unaccompanied import Unaccompanied
from src.features.view import View, load_clocks

FEATURES = (Hazard, Unaccompanied)


class LabelChildren:
    """Who is a child, from the hand labels (in the truth database, person ids are MOT17 ids)."""

    def __init__(self, labels: dict):
        self.kids = {cam: set(lab.get("children") or []) | set(lab.get("children_on_bikes") or [])
                     for cam, lab in labels.items()}

    def update(self, view: View) -> None:
        pass

    def score(self, cam: str, person_id: int) -> float:
        return 1.0 if person_id in self.kids.get(cam, set()) else 0.0


def run_features(con, clocks, th, children=None) -> list[dict]:
    """Replay hazard + unaccompanied on one database; returns their alerts."""
    manager = AlertManager(con, th["alerts"])
    features = [cls(manager, children) for cls in FEATURES]
    t_from, t_to = min(c.start for c in clocks.values()), max(c.end for c in clocks.values())
    replay(con, features, manager, clocks, steps(t_from, t_to, th["replay"]["step_s"]))
    return list_alerts(con)


def same_event(a: dict, gt_id: int | None, t: dict) -> bool:
    """Our alert `a` (about MOT17 person gt_id) and true alert `t`: same feature, zone, person, time."""
    return (a["feature"] == t["feature"] and a["camera_id"] == t["camera_id"]
            and a["details"].get("zone") == t["details"].get("zone") and gt_id == t["details"]["person"]
            and a["t_start"] <= t["t_end"] and t["t_start"] <= a["t_end"])


def main() -> None:
    th = config.load("thresholds")
    cams = config.load("cameras").get("cameras", {})
    with open(config.project_path(th["child"]["labels"]), encoding="utf-8") as f:
        labels = yaml.safe_load(f)
    ours_db = memory_copy(config.project_path(th["pipeline"]["db_path"]))
    clocks = {c: k for c, k in load_clocks(ours_db).items() if c in labels and cams.get(c, {}).get("gt")}
    ours = run_features(ours_db, clocks, th)
    truth = run_features(truth_database(cams, clocks, 0.0), clocks, th, LabelChildren(labels))
    matches = {cam: match_people(ours_db, cam, cams[cam]["gt"], clocks[cam].frames, th["eval"]["iou_threshold"])
               for cam in clocks}

    result = {"main_number": {}, "features": {}}
    print("\nChild alerts (ours vs. the same rules on ground truth + child labels)")
    for feature in (cls.name for cls in FEATURES):
        mine = [a for a in ours if a["feature"] == feature]
        true = [a for a in truth if a["feature"] == feature]
        correct, false_alarms, found = [], [], set()
        for a in mine:
            m = matches[a["camera_id"]].get(a["details"]["person"])
            hits = [i for i, t in enumerate(true) if same_event(a, m and m[0], t)]
            found.update(hits)
            entry = {"alert": f"{a['camera_id']} {a['subject']}", "t": [a["t_start"], a["t_raised"], a["t_end"]],
                     "really": category(m, labels[a["camera_id"]]) + (f" ({PERSON_LIKE[m[1]]})" if m else ""),
                     "gt_id": m and m[0]}
            if hits:
                entry["delay_s"] = round(a["t_raised"] - min(true[i]["t_raised"] for i in hits), 1)
                correct.append(entry)
            else:
                false_alarms.append(entry)
        missed = [{"alert": f"{t['camera_id']} {t['subject']}", "t": [t["t_start"], t["t_raised"], t["t_end"]]}
                  for i, t in enumerate(true) if i not in found]
        result["features"][feature] = {"ours": len(mine), "true": len(true), "correct": correct,
                                       "false_alarms": false_alarms, "missed": missed}
        result["main_number"][feature] = {"correct": len(correct), "false_alarms": len(false_alarms),
                                          "missed": len(missed)}
        print(f"  {feature:<14} ours {len(mine)}  true {len(true)}  correct {len(correct)}  "
              f"false alarms {len(false_alarms)}  missed {len(missed)}")
        for e in correct:
            print(f"    correct  {e['alert']:<28} t {e['t'][0]:.0f}-{e['t'][2]:.0f} s, raised {e['delay_s']:+} s vs truth")
        for e in false_alarms:
            print(f"    false    {e['alert']:<28} t {e['t'][0]:.0f}-{e['t'][2]:.0f} s: really {e['really']}")
        for e in missed:
            print(f"    missed   {e['alert']:<28} t {e['t'][0]:.0f}-{e['t'][2]:.0f} s")
    result["alert_rules"] = {f: th["alerts"][f] for f in ("hazard", "unaccompanied")}
    result["settings"] = {"hazard": th["hazard"], "unaccompanied": th["unaccompanied"]}
    out = config.ROOT / "eval" / "results" / "child_alerts_mot17.json"
    out.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
