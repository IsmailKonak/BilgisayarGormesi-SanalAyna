"""Generate simple RGBA PNG accessories for the virtual mirror app.
Run once: uv run python scripts/generate_assets.py
"""
from pathlib import Path
from PIL import Image, ImageDraw

ASSETS = Path(__file__).parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)


def make_glasses(path: Path, w: int = 320, h: int = 110) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Left lens
    d.ellipse([8, 8, 130, 102], outline=(20, 20, 20, 240), width=7)
    # Right lens
    d.ellipse([190, 8, 312, 102], outline=(20, 20, 20, 240), width=7)
    # Bridge
    d.line([130, 55, 190, 55], fill=(20, 20, 20, 240), width=5)
    # Left temple arm
    d.line([8, 55, 0, 55], fill=(20, 20, 20, 240), width=5)
    # Right temple arm
    d.line([312, 55, 320, 55], fill=(20, 20, 20, 240), width=5)
    img.save(path)
    print(f"  Created {path}")


def make_hat(path: Path, w: int = 300, h: int = 260) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Brim (ellipse at bottom)
    d.ellipse([0, 195, 300, 255], fill=(35, 22, 10, 235))
    # Crown (rectangle)
    d.rectangle([55, 25, 245, 205], fill=(35, 22, 10, 235))
    # Hat band
    d.rectangle([55, 172, 245, 198], fill=(110, 65, 20, 235))
    img.save(path)
    print(f"  Created {path}")


def make_mustache(path: Path, w: int = 220, h: int = 90) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Left lobe
    d.ellipse([5, 8, 118, 82], fill=(45, 28, 15, 235))
    # Right lobe
    d.ellipse([102, 8, 215, 82], fill=(45, 28, 15, 235))
    img.save(path)
    print(f"  Created {path}")


if __name__ == "__main__":
    print("Generating assets...")
    make_glasses(ASSETS / "glasses.png")
    make_hat(ASSETS / "hat.png")
    make_mustache(ASSETS / "mustache.png")
    print("Done.")
