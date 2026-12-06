"""Load YAML settings from config/."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


def is_demo() -> bool:
    profile = os.environ.get("SENTRY_DASHBOARD_PROFILE", "live").lower()
    if profile not in {"live", "demo"}:
        raise ValueError("SENTRY_DASHBOARD_PROFILE must be live or demo.")
    return profile == "demo"


def _path(name: str) -> Path:
    if is_demo() and name in {"cameras", "zones", "thresholds"}:
        return CONFIG_DIR / "demo" / f"{name}.yaml"
    return CONFIG_DIR / f"{name}.yaml"


def load(name: str) -> dict:
    """Load config/<name>.yaml as a dict."""
    with open(_path(name), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def project_path(p: str) -> Path:
    """Resolve a path from config relative to the project root."""
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _header(path: Path) -> str:
    """The comment lines at the top of a settings file (kept when the file is rewritten)."""
    if not path.exists():
        return ""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines) + "\n" if lines else ""


def _write(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(text)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)                      # one step: a reader never sees half a file


def save(name: str, data: dict) -> None:
    """Write config/<name>.yaml (used by the dashboard's Settings page). The comment block at the
    top of the file is kept; comments further down are not."""
    path = _path(name)
    _write(path, _header(path) + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))


def save_zones(zones: dict[str, dict]) -> None:
    """Write config/zones.yaml: one zone per block, its corners on one line."""
    import json
    path = _path("zones")
    out = [_header(path) + "zones:" + ("" if zones else " {}")]
    for zone, z in zones.items():
        out.append(f"  {zone}:")
        for key, value in z.items():
            if key != "points":
                out.append(f"    {key}: {json.dumps(value, ensure_ascii=False)}")
        points = ", ".join(f"[{round(x)}, {round(y)}]" for x, y in z["points"])
        out.append(f"    points: [{points}]")
    _write(path, "\n".join(out) + "\n")
