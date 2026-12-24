"""Extract a deterministic, class-stratified frozen-test sample for Android tests.

Only images/labels already present in both the 640 and 960 frozen archives are
selected. This is a screening sample, never a substitute for the full test set.
"""

import hashlib
import json
import random
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    640: ROOT / "dataset_v2/datasets/sh17_pictor_construction_v2_640_v1.tar.gz",
    960: ROOT / "final_adjustments/datasets/sh17_pictor_construction_v2_960_v1.tar.gz",
}
DEST = ROOT.parent / "PPEMobilePlatform/app/src/androidTest/assets/samples"
FORCED = {
    "construction_image1.jpeg", "construction_image10.jpeg",
    "pictor__image_from_china(1015).jpg", "sh17__pexels-photo-9226957.jpeg",
}
SEED = 20261015
TARGET_PER_CLASS = 12


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def index(archive_path, size, read_labels):
    prefix = f"sh17_pictor_construction_v2_{size}/"
    images = {}
    labels = {}
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.name.startswith(prefix + "images/test/") and member.isfile():
                images[Path(member.name).stem] = Path(member.name).name
            elif member.name.startswith(prefix + "labels/test/") and member.isfile():
                labels[Path(member.name).stem] = (archive.extractfile(member).read().decode()
                                                  if read_labels else None)
    return images, labels


def main():
    rng = random.Random(SEED)
    small_images, small_labels = index(ARCHIVES[640], 640, True)
    large_images, large_labels = index(ARCHIVES[960], 960, False)
    common = sorted(set(small_images) & set(small_labels) & set(large_images) & set(large_labels))
    by_class = {c: [] for c in range(5)}
    counts = {}
    for stem in common:
        classes = {int(line.split()[0]) for line in small_labels[stem].splitlines() if line.strip()}
        counts[stem] = classes
        for c in classes:
            by_class[c].append(stem)
    selected = {Path(name).stem for name in FORCED}
    for c in range(5):
        pool = by_class[c][:]
        rng.shuffle(pool)
        selected.update(pool[:TARGET_PER_CLASS])
    selected = sorted(selected)
    assert all(Path(name).stem in selected for name in FORCED)
    assert len(selected) >= 40, len(selected)
    for size, archive_path in ARCHIVES.items():
        found = {"images": set(), "labels": set()}
        with tarfile.open(archive_path, "r|gz") as archive:
            for member in archive:
                if not member.isfile() or Path(member.name).stem not in selected:
                    continue
                if "/images/test/" in member.name:
                    folder = "images"
                elif "/labels/test/" in member.name:
                    folder = "labels"
                else:
                    continue
                target = DEST / str(size) / folder / Path(member.name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                content = archive.extractfile(member).read()
                if target.exists() and target.read_bytes() != content:
                    raise ValueError(f"Existing diagnostic asset differs: {target}")
                target.write_bytes(content)
                found[folder].add(Path(member.name).stem)
        assert found["images"] == set(selected) and found["labels"] == set(selected)
    names = [small_images[stem] for stem in selected]
    manifest = {
            "purpose": "deterministic_stratified_smoke_not_map",
            "seed": SEED, "target_per_class": TARGET_PER_CLASS,
            "archive_sha256": {str(size): sha(path) for size, path in ARCHIVES.items()},
            "images": names,
            "source_prefix_counts": {
                prefix: sum(name.startswith(prefix) for name in names)
                for prefix in ("construction", "pictor", "sh17")
            },
            "images_containing_class": {
                str(c): sum(c in counts[stem] for stem in selected) for c in range(5)
            },
    }
    (DEST / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "images"}, indent=2))


if __name__ == "__main__":
    main()
