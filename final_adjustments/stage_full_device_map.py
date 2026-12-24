"""Stage only the frozen test split for Android on-device W8A32 AP screening."""

import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "final_adjustments/device_map_v1/frozen_v2"
SOURCES = {
    640: (ROOT / "dataset_v2/datasets/sh17_pictor_construction_v2_640_v1.tar.gz",
          "10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa"),
    960: (ROOT / "final_adjustments/datasets/sh17_pictor_construction_v2_960_v1.tar.gz",
          "4591dad0f56bea8e61118b4dd4f2f9d7756e35d5aaf481e12979b137759d2b97"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for size, (archive_path, expected_hash) in SOURCES.items():
        actual_hash = sha256(archive_path)
        if actual_hash != expected_hash:
            raise ValueError(f"Archive SHA-256 mismatch for {size}: {actual_hash}")
        dest = OUTPUT / str(size)
        dest.mkdir(parents=True, exist_ok=True)
        prefix = f"sh17_pictor_construction_v2_{size}/"
        with tarfile.open(archive_path, "r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                if not (member.name.startswith(prefix + "images/test/") or
                        member.name.startswith(prefix + "labels/test/")):
                    continue
                relative = Path(member.name.removeprefix(prefix))
                target = (dest / relative).resolve()
                if dest.resolve() not in target.parents:
                    raise ValueError(f"Unsafe archive member: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("wb") as output:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(chunk)
        images = sorted(p for p in (dest / "images/test").iterdir() if p.is_file())
        labels = sorted(p for p in (dest / "labels/test").iterdir() if p.is_file())
        if len(images) != 1107 or len(labels) != 1107:
            raise ValueError(f"Unexpected split for {size}: {len(images)} images, {len(labels)} labels")
        if {p.stem for p in images} != {p.stem for p in labels}:
            raise ValueError(f"Image/label mismatch for {size}")
        manifest = {
            "purpose": "full_frozen_test_staging_for_device_map_screen",
            "size": size,
            "archive_sha256": expected_hash,
            "images": len(images),
            "labels": len(labels),
            "image_bytes": sum(p.stat().st_size for p in images),
            "image_names_sha256": hashlib.sha256("\n".join(p.name for p in images).encode()).hexdigest(),
        }
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
