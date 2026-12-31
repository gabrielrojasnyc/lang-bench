"""Usage: photos.py <coco zip> <output>

Decodes the first 1,000 COCO photos once, so that every language starts from the same bytes. Each photo is scaled
to fit 640 x 640, centered on gray, and stored as 640 x 640 x 3 red, green, blue bytes, one photo after another.
"""

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

COUNT = 1000
SIZE = 640
GRAY = (114, 114, 114)


def letterbox(encoded: bytes) -> bytes:
    photo = Image.open(io.BytesIO(encoded)).convert("RGB")
    scale = SIZE / max(photo.size)
    width, height = (round(side * scale) for side in photo.size)
    canvas = Image.new("RGB", (SIZE, SIZE), GRAY)
    canvas.paste(photo.resize((width, height), Image.Resampling.BILINEAR), ((SIZE - width) // 2, (SIZE - height) // 2))
    return canvas.tobytes()


def main() -> None:
    archive, output = Path(sys.argv[1]), Path(sys.argv[2])
    with zipfile.ZipFile(archive) as photos:
        names = sorted(name for name in photos.namelist() if name.endswith(".jpg"))[:COUNT]
        encoded = [photos.read(name) for name in names]
    partial = output.with_suffix(".part")
    with ThreadPoolExecutor() as pool, partial.open("wb") as file:
        file.writelines(pool.map(letterbox, encoded))
    partial.rename(output)
    print(f"prepared {len(names)} photos, {names[0]} to {names[-1]}")


if __name__ == "__main__":
    main()
