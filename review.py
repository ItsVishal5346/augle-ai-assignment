"""Build numbered contact sheets for visual review of collected or labeled images."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from common import DATA, MANIFEST, OUTPUT, read


def sheets(records: list, source: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for offset in range(0, len(records), 24):
        page = Image.new("RGB", (1000, 6 * 170), "white")
        pen = ImageDraw.Draw(page)
        for i, row in enumerate(records[offset : offset + 24]):
            x, y = (i % 4) * 250, (i // 4) * 170
            with Image.open(source / row["file_name"]) as original:
                thumb = ImageOps.contain(original.convert("RGB"), (246, 148))
            page.paste(thumb, (x + (250 - thumb.width) // 2, y))
            pen.text((x + 8, y + 149), str(row["id"]), fill="black")
        path = destination / f"sheet-{offset // 24 + 1:02}.jpg"
        page.save(path, quality=88)
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    directory = DATA / "raw" if args.raw else OUTPUT / "annotations"
    for result in sheets(read(MANIFEST), directory, OUTPUT / "review" / directory.name):
        print(result)
