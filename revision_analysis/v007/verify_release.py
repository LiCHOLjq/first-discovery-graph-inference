"""Verify this distribution and, optionally, install its six frozen model files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
BASE_MANIFEST_SHA256 = "d39adb21c0f290183019cd6a3fd2606f18740a3196adfa4b94c33879dcdfc69d"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_file(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise SystemExit(f"Missing file or unexpected SHA-256: {path}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Root of the original observations checkout")
    parser.add_argument("--install-weights", action="store_true",
                        help="Copy verified state dictionaries to the filenames expected by the original experiments")
    args = parser.parse_args()
    repo = args.repo.resolve()
    release = json.loads((HERE/"SHA256.json").read_text(encoding="utf-8"))
    for rel, expected in release.items():
        check_file(HERE/rel, expected)
    check_file(repo/"checksums.json", BASE_MANIFEST_SHA256)
    originals = json.loads((repo/"checksums.json").read_bytes())
    for rel, expected in originals.items():
        check_file(repo/rel, expected)
    checkpoints = json.loads((repo/"checkpoint_hashes.json").read_bytes())
    if len(checkpoints) != 6:
        raise SystemExit("Expected the six original frozen fits")
    installs = []
    for rel, expected in checkpoints.items():
        src = HERE/"models"/"weights"/Path(rel).name
        check_file(src, expected)
        dest = repo/"artifact"/rel
        if args.install_weights:
            if dest.exists():
                check_file(dest, expected)
            else:
                installs.append((src, dest))
    for src, dest in installs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            shutil.copyfile(src, temp_path)
            check_file(temp_path, sha(src))
            try:
                os.link(temp_path, dest)
            except FileExistsError:
                check_file(dest, sha(src))
        finally:
            temp_path.unlink()
    print(f"Verified {len(release)} revision files, {len(originals)} original files and {len(checkpoints)} checkpoints.")
    if args.install_weights:
        print(f"Installed {len(installs)} weight files; all six now match the original experiment paths and hashes.")

if __name__ == "__main__":
    main()
