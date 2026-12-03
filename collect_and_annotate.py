"""Collect licensed Commons and Flickr photographs, then label them with Grounding DINO."""

import argparse
import hashlib
import html
import io
import json
import os
import re
import time
from collections import deque
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from common import COCO, DATA, MANIFEST, OUTPUT, ROOT, config, device_for, digest, read, write

API = "https://commons.wikimedia.org/w/api.php"
AGENT = "AugleVisionAssignment/1.0 (educational image curation; Wikimedia Commons)"
LICENSE = re.compile(r"^(CC (?:BY(?:-SA)? [1-4]\.\d|0)|CC0|Public domain)$", re.I)


def event(action: str, **fields) -> None:
    print(json.dumps({"event": action, **fields}, ensure_ascii=True), flush=True)


def dhash(image: Image.Image) -> str:
    grey = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = [grey[y * 9 + x] > grey[y * 9 + x + 1] for y in range(8) for x in range(8)]
    return f"{sum(int(bit) << i for i, bit in enumerate(bits)):016x}"


def too_similar(value: str, others, radius: int) -> bool:
    return any((int(value, 16) ^ int(other, 16)).bit_count() <= radius for other in others)


def clean(value: str) -> str:
    return html.unescape(re.sub("<[^>]+>", "", value)).strip()


def scene_key(title: str) -> str:
    """Keep numbered photographic series together even when their views differ."""
    stem = title.removeprefix("File:").rsplit(".", 1)[0].casefold()
    return re.sub(r"(?:[\s_-]+\(?\d+\)?)+$", "", stem).strip()


def request(fetch, url: str, delay: float):
    from playwright.sync_api import Error

    for attempt in range(4):
        time.sleep(delay)
        try:
            response = fetch(url, timeout=60000)
        except Error as exc:
            event("retry", attempt=attempt + 1, reason=str(exc).splitlines()[0], url=url)
            if attempt == 3:
                raise
            time.sleep(2**attempt)
            continue
        if response is None:
            raise RuntimeError(f"Missing browser response for {url}")
        status = response.status
        if status == 429 or 500 <= status < 600:
            retry = response.headers.get("retry-after", "")
            try:
                server_delay = (
                    int(retry)
                    if retry.isdigit()
                    else parsedate_to_datetime(retry).timestamp() - time.time()
                )
            except (ValueError, TypeError, OverflowError):
                server_delay = 0
            wait = max(2**attempt, server_delay)
            event("backoff", status=status, seconds=wait, url=url)
            time.sleep(wait)
            continue
        if status != 200:
            raise ValueError(f"HTTP {status} for {url}")
        return response
    raise RuntimeError(f"Repeated transient failure for {url}")


def candidates(page, settings: dict):
    """Navigate live API pages, interleave categories and follow continuation tokens."""
    queue = deque((name, {}) for name in settings["categories"])
    while queue:
        category, cursor = queue.popleft()
        event("browse", category=category, continued=bool(cursor))
        params = dict(
            action="query",
            format="json",
            formatversion=2,
            generator="categorymembers",
            gcmtitle="Category:" + category,
            gcmtype="file",
            gcmlimit=25,
            prop="imageinfo",
            iiprop="url|extmetadata|mime|size",
            iiurlwidth=1280,
            **cursor,
        )
        response = request(page.goto, API + "?" + urlencode(params), settings["delay"])
        result = response.json()
        if "error" in result:
            raise RuntimeError(result["error"])
        for record in result.get("query", {}).get("pages", []):
            if "imageinfo" in record:
                yield category, record
        if "continue" in result:
            queue.append((category, result["continue"]))


def flickr_candidates(page, settings: dict):
    """Discover licensed Flickr photographs via paginated Openverse search."""
    tagged = settings.get("flickr_tag_queries", [])
    queue = deque((query, 1) for query in [*tagged, *settings["flickr_queries"]])
    while queue:
        query, number = queue.popleft()
        params = dict(
            q=query,
            format="json",
            source="flickr",
            license="by,by-sa,cc0,pdm",
            page_size=12,
            page=number,
        )
        if query not in tagged:
            params["search_fields"] = "title"
        event("browse", source="Openverse", query=query, page=number)
        result = request(
            page.goto,
            "https://api.openverse.org/v1/images/?" + urlencode(params),
            settings["delay"],
        ).json()
        for item in result["results"]:
            title = item.get("title") or ""
            if query not in tagged and not re.search(
                r"robot|fanuc|kuka|manipulator|baxter|motoman", title, re.I
            ):
                continue
            if re.search(
                r"controller|shipping crate|diagram|advertisement|quảng cáo|dịch vụ|satellite|canadarm",
                title,
                re.I,
            ):
                continue
            landing = item.get("foreign_landing_url", "")
            match = re.fullmatch(r"https://(?:www\.)?flickr\.com/photos/[^/]+/(\d+)/?", landing)
            if not match or not item.get("url", "").startswith("https://live.staticflickr.com/"):
                continue
            license_name = {
                "by": "CC BY " + str(item["license_version"]),
                "by-sa": "CC BY-SA " + str(item["license_version"]),
                "pdm": "Public domain",
                "cc0": "CC0",
            }.get(item["license"])
            if not license_name or not item.get("license_url") or not item.get("creator"):
                continue
            meta = dict(
                LicenseShortName=license_name,
                LicenseUrl=item["license_url"],
                Artist=item["creator"],
                Credit=item.get("creator_url") or landing,
            )
            info = dict(
                width=item.get("width") or 0,
                height=item.get("height") or 0,
                url=item["url"],
                descriptionurl=landing,
                mime="image/jpeg",
                extmetadata={k: {"value": v} for k, v in meta.items()},
            )
            yield (
                query,
                dict(
                    provider="flickr",
                    pageid=10**12 + int(match[1]),
                    title=item["title"],
                    imageinfo=[info],
                ),
            )
        if number < min(result.get("page_count", 1), 6):
            queue.append((query, number + 1))


def save_candidate(record, category, context, settings, raw_dir, known):
    info = record["imageinfo"][0]
    meta = {k: clean(str(v.get("value", ""))) for k, v in info["extmetadata"].items()}
    license_name = meta.get("LicenseShortName", "")
    if not LICENSE.fullmatch(license_name) or info["mime"] not in {"image/jpeg", "image/png"}:
        return None
    if (
        max(info["width"], info["height"]) < settings["min_long"]
        or min(info["width"], info["height"]) < settings["min_short"]
    ):
        return None
    url = info.get("thumburl") if max(info["width"], info["height"]) > 1600 else None
    if url and min(info.get("thumbwidth", 0), info.get("thumbheight", 0)) < settings["min_short"]:
        url = None
    provider = record.get("provider", "commons")
    if provider == "flickr":
        landing = request(context.request.get, info["descriptionurl"], settings["delay"])
        try:
            # Flickr exposes the photo's current license in its structured data.
            links = re.findall(
                r'"license"\s*:\s*"(https?://creativecommons\.org/[^"]+)"', landing.text()
            )

            def canonical(link):
                return link.split("://", 1)[-1].rstrip("/")

            if canonical(meta["LicenseUrl"]) not in {canonical(link) for link in links}:
                return None
        finally:
            landing.dispose()
    response = request(context.request.get, url or info["url"], settings["delay"])
    try:
        with Image.open(io.BytesIO(response.body())) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    finally:
        response.dispose()
    image.thumbnail((settings["max_long"],) * 2, Image.Resampling.LANCZOS)
    if min(image.size) < settings["min_short"] or max(image.size) < settings["min_long"]:
        return None
    fingerprint = dhash(image)
    if too_similar(fingerprint, (r["dhash"] for r in known), settings["hash_distance"]):
        return None
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=92)
    content = output.getvalue()
    sha = hashlib.sha256(content).hexdigest()
    if any(r["sha256"] == sha for r in known):
        return None
    name = f"{provider}_{record['pageid']}.jpg"
    (raw_dir / name).write_bytes(content)
    return dict(
        id=record["pageid"],
        file_name=name,
        width=image.width,
        height=image.height,
        title=record["title"],
        source=info["descriptionurl"],
        original_url=info["url"],
        retrieved_url=url or info["url"],
        artist=meta.get("Artist", ""),
        credit=meta.get("Credit", ""),
        license_name=license_name,
        license_url=meta.get("LicenseUrl", ""),
        category=category,
        sha256=sha,
        dhash=fingerprint,
    )


def collect(settings: dict, target: int, channel: str | None, provider: str = "commons") -> None:
    from playwright.sync_api import sync_playwright

    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = read(MANIFEST) if MANIFEST.exists() else []
    exclusions = DATA / "review_exclusions.json"
    rejected = {int(k) for k in read(exclusions)} if exclusions.exists() else set()
    if any(r["id"] in rejected for r in records):
        previous = records
        records = [r for r in previous if r["id"] not in rejected]
        write(MANIFEST, records)
        archive = DATA / "rejected"
        archive.mkdir(exist_ok=True)
        for r in previous:
            if r["id"] in rejected and (raw / r["file_name"]).exists():
                (raw / r["file_name"]).replace(archive / r["file_name"])
    for row in records:
        if hashlib.sha256((raw / row["file_name"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Manifest checksum mismatch for {row['file_name']}")
    seen = {r["id"] for r in records} | rejected
    if len(records) >= target:
        return
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel, headless=True)
        context = browser.new_context(user_agent=os.getenv("COMMONS_USER_AGENT", AGENT))
        page = context.new_page()
        discover = flickr_candidates if provider == "flickr" else candidates
        for category, item in discover(page, settings):
            if item["pageid"] in seen:
                continue
            seen.add(item["pageid"])
            try:
                accepted = save_candidate(item, category, context, settings, raw, records)
            except (ValueError, UnidentifiedImageError, OSError, RuntimeError) as exc:
                event("skipped", title=item["title"], reason=str(exc))
                continue
            if accepted:
                records.append(accepted)
                write(MANIFEST, records)
                event("accepted", count=len(records), title=accepted["title"])
            if len(records) >= target:
                break
        browser.close()
    if len(records) < target:
        raise RuntimeError(
            f"Accepted {len(records)} of {target}. Extend relevant source categories."
        )


def model_source(settings: dict) -> tuple[str, dict]:
    cached = ROOT / ".cache" / settings["revision"]
    if (cached / "model.safetensors").is_file():
        return str(cached), {"local_files_only": True}
    return settings["model"], {"revision": settings["revision"]}


def annotate(settings: dict, device_name: str, minimum: int) -> None:
    import torch
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from validation import checked_report

    rows = read(MANIFEST)
    if len(rows) < minimum:
        raise ValueError(f"Need {minimum} collected images; found {len(rows)}")
    source, options = model_source(settings)
    processor = AutoProcessor.from_pretrained(source, **options)
    device = device_for(device_name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(source, **options).eval().to(device)
    images, annotations, review = [], [], []
    licenses = sorted({(r["license_name"], r["license_url"]) for r in rows})
    previews = OUTPUT / "annotations"
    previews.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = DATA / "raw" / row["file_name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed since collection: {path}")
        with Image.open(path) as original:
            image = original.convert("RGB")
        cache = DATA / "label_cache" / (digest([row["sha256"], settings]) + ".json")
        if cache.exists():
            found = read(cache)
        else:
            inputs = processor(images=image, text=settings["prompt"], return_tensors="pt").to(
                device
            )
            with torch.inference_mode():
                outputs = model(**inputs)
                result = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=settings["threshold"],
                    text_threshold=settings["text_threshold"],
                    target_sizes=[(image.height, image.width)],
                )[0]
            boxes, scores = result["boxes"].float().cpu(), result["scores"].float().cpu()
            boxes[:, 0::2].clamp_(0, image.width)
            boxes[:, 1::2].clamp_(0, image.height)
            valid = (
                (boxes[:, 2:] > boxes[:, :2]).all(1) & boxes.isfinite().all(1) & scores.isfinite()
            )
            boxes, scores = boxes[valid], scores[valid]
            found = [
                (boxes[i].tolist(), float(scores[i])) for i in nms(boxes, scores, settings["nms"])
            ]
            write(cache, found)
        images.append(
            {
                **{k: row[k] for k in ("id", "file_name", "width", "height", "sha256", "dhash")},
                "license": licenses.index((row["license_name"], row["license_url"])) + 1,
                "coco_url": row["source"],
                "scene": (
                    "Flickr contributor " + (row["credit"] or row["artist"])
                    if row["file_name"].startswith("flickr_")
                    else scene_key(row["title"])
                ),
            }
        )
        draw = ImageDraw.Draw(image)
        for (x, y, x2, y2), score in found:
            width, height = x2 - x, y2 - y
            annotations.append(
                dict(
                    id=len(annotations) + 1,
                    image_id=row["id"],
                    category_id=1,
                    bbox=[x, y, width, height],
                    area=width * height,
                    iscrowd=0,
                    score=score,
                )
            )
            draw.rectangle([x, y, x2, y2], outline="lime", width=4)
            draw.text((x, y), f"{score:.2f}", fill="yellow", stroke_width=1, stroke_fill="black")
        if not found or any(score < settings["review_below"] for _, score in found):
            review.append(
                {"image_id": row["id"], "file_name": path.name, "scores": [s for _, s in found]}
            )
        image.thumbnail((640, 480))
        image.save(previews / path.name)
        event("labeled", image_id=row["id"], count=len(found))
    coco = dict(
        info={
            "description": "Industrial robotic arms, Grounding DINO pseudo-labels",
            "labeler": settings,
        },
        licenses=[dict(id=i, name=n, url=u) for i, (n, u) in enumerate(licenses, 1)],
        images=images,
        annotations=annotations,
        categories=[dict(id=1, name="industrial robotic arm", supercategory="machine")],
    )
    checked_report(coco, DATA / "raw")
    write(COCO, coco)
    write(OUTPUT / "audit_reports" / "manual_review.json", review)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "annotate", "all", "validate"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", choices=("commons", "flickr"), default="commons")
    parser.add_argument("--target", type=int)
    parser.add_argument("--channel", help="Installed browser channel, e.g. chrome or msedge")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    cfg = config(args.config)
    target = args.target if args.target is not None else cfg["collection"]["target"]
    if target < 1:
        parser.error("target must be positive")
    if args.action in ("collect", "all"):
        from filelock import FileLock

        DATA.mkdir(parents=True, exist_ok=True)
        with FileLock(str(DATA / "collection.lock"), timeout=0):
            collect(cfg["collection"], target, args.channel, args.source)
    if args.action in ("annotate", "all"):
        annotate(cfg["annotation"], args.device, target)
    if args.action == "validate":
        from validation import checked_report

        checked_report(read(COCO), DATA / "raw")


if __name__ == "__main__":
    main()
