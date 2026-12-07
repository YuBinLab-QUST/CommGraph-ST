"""Download or verify the pinned Geneformer source and V2-316M checkpoint.

Input: repository-relative lock JSON and optional source/model directories.
Output: SHA256-verified source and model files; installation is a separate step.
"""
import argparse
import hashlib
import json
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "configs/geneformer_artifacts.json"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", choices=["source", "model"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    spec = json.loads(LOCK.read_text())[args.artifact]
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=spec["repository"], revision=spec["revision"], local_dir=args.directory,
            allow_patterns=list(spec["sha256"]),
        )
    for name, expected in spec["sha256"].items():
        path = args.directory / name
        if digest(path) != expected:
            raise ValueError(f"SHA256 mismatch: {path}")
    print(f"Verified {args.artifact} files at revision {spec['revision']}")


if __name__ == "__main__":
    main()
