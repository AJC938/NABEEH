"""Download the pretrained OSNet ReID weights (torchreid model zoo) if they are missing.

Usage: python -m src.models.download_weights
YOLO weights download themselves on first use.
"""
from src import config

# osnet_ain_x1_0 trained on MSMT17 — torchreid model zoo (Google Drive file id)
OSNET_AIN_MSMT17_ID = "1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal"


def main() -> None:
    import gdown
    path = config.project_path(config.load("thresholds")["reid"]["weights"])
    if path.exists():
        print(f"already there: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=OSNET_AIN_MSMT17_ID, output=str(path), quiet=False)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
