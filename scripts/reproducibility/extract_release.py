"""Verify and extract datasets-v1.0 ZIPs into their native sample directories.

Input: a directory with the Release ZIPs, manifest and SHA256 checksums.
Output: selected sample directories under --output-dir; nested files stay compressed.
"""
import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ARCHIVES = (
    "Breast_cancer.zip", "CRC_Visium.zip", "Human_lymph_node.zip",
    "DLPFC_151507.zip", "PDAC1.zip", "HGSOC_P5.zip", "CosMx_NSCLC_TMA2.zip",
)


def digest(handle):
    checksum = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--archive", choices=ARCHIVES, action="append")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    checks = {}
    for line in (args.archive_dir / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            checksum, name = line.split()
            checks[name.lstrip("*")] = checksum
    with (args.archive_dir / "dataset_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = list(csv.DictReader(handle))
    for name in dict.fromkeys(args.archive or ARCHIVES):
        source = args.archive_dir / name
        with source.open("rb") as handle:
            if digest(handle) != checks.get(name):
                raise ValueError(f"Unexpected archive checksum: {source}")
        expected = {r["file"]: r for r in manifest if r["archive"] == name}
        with ZipFile(source) as archive:
            members = [entry for entry in archive.infolist() if not entry.is_dir()]
            if {entry.filename for entry in members} != set(expected) or len(members) != len(expected):
                raise ValueError(f"Unexpected member list: {source}")
            for entry in members:
                path = PurePosixPath(entry.filename)
                if len(path.parts) < 2 or path.parts[0] != source.stem or ".." in path.parts or "\\" in entry.filename:
                    raise ValueError(f"Unsafe archive member: {entry.filename}")
                with archive.open(entry) as handle:
                    row = expected[entry.filename]
                    if entry.file_size != int(row["size_bytes"]) or digest(handle) != row["sha256"]:
                        raise ValueError(f"Member integrity check failed: {entry.filename}")
            if not args.verify_only:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                target = args.output_dir / source.stem
                if target.exists():
                    raise FileExistsError(target)
                with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
                    for entry in members:
                        dest = Path(tmp) / entry.filename
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(entry) as handle, dest.open("xb") as output:
                            shutil.copyfileobj(handle, output)
                    (Path(tmp) / source.stem).rename(target)
        print(f"Verified {name} ({len(members)} files)")


if __name__ == "__main__":
    main()
