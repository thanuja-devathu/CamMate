"""Explicit, checksum-verified acquisition of the face models."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "models" / "face-models.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "face")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replace", action="store_true", help="Confirm replacement of mismatching existing files")
    args = parser.parse_args()
    inventory = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, info in inventory.items():
        target = args.model_dir / name
        print(f"{info['name']} {info['version']}: {info['url']}")
        print(f"  SHA-256 {info['sha256']} -> {target}")
        if args.dry_run:
            continue
        if target.exists():
            if sha256(target) == info["sha256"]:
                print("  Existing file verified; skipped.")
                continue
            if not args.replace:
                print(f"  Refusing to overwrite {target}; pass --replace to confirm.", file=sys.stderr)
                return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".model-", delete=False) as output:
                temporary = Path(output.name)
                with urllib.request.urlopen(info["url"], timeout=30) as response:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            if sha256(temporary) != info["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
            if args.replace:
                os.replace(temporary, target)
            else:
                os.link(temporary, target)
            print("  Downloaded and verified.")
        except (OSError, ValueError, urllib.error.URLError) as error:
            print(f"  Failed to acquire {name} from {info['url']}: {error}", file=sys.stderr)
            return 1
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
