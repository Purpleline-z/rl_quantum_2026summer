"""Write a SHA-256 manifest of every file under a folder.

Usage:  python hash_image_manifest.py <folder> <output.csv>

Columns: relative_path, bytes, sha256. The manifest is a few hundred KB, so it can be
shared when the data itself is too large to upload. Comparing two manifests by sha256
shows which images are new, changed, or identical, regardless of folder layout.
"""
import csv
import hashlib
import sys
from pathlib import Path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    root, output = Path(sys.argv[1]), Path(sys.argv[2])
    if not root.is_dir():
        sys.exit(f"Not a folder: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "bytes", "sha256"])
        for path in files:
            writer.writerow([path.relative_to(root).as_posix(), path.stat().st_size, sha256_of(path)])
    print(f"Wrote {len(files)} rows to {output}")


if __name__ == "__main__":
    main()
