"""The dashboard's app icon = the NABEEH design system's app icon (eye on a black rounded tile,
assets/nabeeh-app-icon.png from the design system's logos/png) ->
src/dashboard/assets/icon.png (browser tab / app window) and icon.ico (desktop shortcut).
Run once: python -m src.dashboard.make_icon"""
from pathlib import Path

from PIL import Image

ASSETS = Path(__file__).parent / "assets"


def main() -> None:
    img = Image.open(ASSETS / "nabeeh-app-icon.png").convert("RGBA")
    img.resize((256, 256), Image.LANCZOS).save(ASSETS / "icon.png")
    img.save(ASSETS / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"wrote {ASSETS / 'icon.png'} and icon.ico")


if __name__ == "__main__":
    main()
