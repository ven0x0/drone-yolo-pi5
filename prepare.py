"""Convert the official DUT-Anti-UAV detection archives without extracting paths."""
import argparse
import json
import shutil
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile


def labels(xml, source="XML"):
    """Turn pixel corners into YOLO center coordinates and box sizes."""
    root = ET.fromstring(xml)
    w, h = (int(root.findtext(f"size/{key}", "0")) for key in ("width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")
    rows = []
    for obj in root.findall("object"):
        if obj.findtext("name", "").strip().lower() not in {"uav", "drone"}:
            raise ValueError("Unexpected class")
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{key}", "nan"))
                          for key in ("xmin", "ymin", "xmax", "ymax"))
        # Some DUT boxes end one pixel beyond the right or bottom edge.
        if x2 == w + 1:
            x2 = w
        if y2 == h + 1:
            y2 = h
        if not (0 <= x1 <= x2 <= w and 0 <= y1 <= y2 <= h):
            raise ValueError(f"Invalid box {(x1, y1, x2, y2)} for {w}x{h}")
        if x1 == x2 or y1 == y2:
            warnings.warn(f"{source}: skipping zero-area box {(x1, y1, x2, y2)}")
            continue
        box = ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
        rows.append("0 " + " ".join(f"{v:.8f}" for v in box) + "\n")
    if not rows and root.findall("object"):
        raise ValueError("No valid boxes left for this image")
    return "".join(rows)


def convert(archive, dest, split):
    """Pair images with XML by stem, keeping each split independent."""
    images = dest / "images" / split
    annotations = dest / "labels" / split
    images.mkdir(parents=True)
    annotations.mkdir(parents=True)
    files = {".jpg": {}, ".xml": {}}
    with ZipFile(archive) as z:
        for member in z.infolist():
            path = Path(member.filename.replace("\\", "/"))
            ext = path.suffix.lower()
            if member.is_dir() or ext not in files or path.name.startswith(".") or "__MACOSX" in path.parts:
                continue
            if path.stem in files[ext]:
                raise ValueError(f"Duplicate: {path}")
            files[ext][path.stem] = member
        jpg, xml = files[".jpg"], files[".xml"]
        if not jpg or jpg.keys() != xml.keys():
            raise ValueError(f"{archive}: expected matched JPG/XML pairs, check {sorted(jpg.keys() ^ xml.keys())[:5]}")
        boxes = 0
        for index, key in enumerate(sorted(jpg)):
            try:
                rows = labels(z.read(xml[key]), xml[key].filename)
            except (ValueError, ET.ParseError) as error:
                raise ValueError(f"{xml[key].filename}: {error}") from error
            boxes += rows.count("\n")
            (annotations / f"{index:05}.txt").write_text(rows, encoding="utf-8")
            with z.open(jpg[key]) as src, (images / f"{index:05}.jpg").open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if not boxes:
            raise ValueError(f"{archive}: no objects")
        print(f"{split}: {len(jpg)} images, {boxes} boxes")


def prepare(raw, output):
    """Publish the dataset only after every archive passes validation."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new --output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "dataset"
        config = [f"path: {json.dumps(output.as_posix())}", "names: [drone]"]
        for split in ("train", "val", "test"):
            archive = raw / f"{split}.zip"
            if split == "test" and not archive.exists():
                continue
            convert(archive, dest, split)
            config.append(f"{split}: images/{split}")
        (dest / "data.yaml").write_text("\n".join(config) + "\n", encoding="utf-8")
        # Windows can briefly lock newly written files during indexing.
        for attempt in range(6):
            try:
                dest.rename(output)
                break
            except PermissionError:
                if attempt == 5 or output.exists():
                    raise
                time.sleep(0.25 * 2**attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    prepare(args.raw, args.output)
