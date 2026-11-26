"""Copy exact upstream inputs from a local cache, or explicitly download them."""
from pathlib import Path
from urllib.request import urlopen, Request
import argparse
import hashlib
import json
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="One or more filenames from inputs.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-dir", type=Path, help="Directory with upstream archives under their listed filenames")
    group.add_argument("--download", action="store_true", help="Fetch only the explicitly named upstream archives")
    args = parser.parse_args()
    entries = {row["filename"]: row for row in json.loads((ROOT / "inputs.json").read_text())}
    if unknown := set(args.names) - entries.keys():
        parser.error("Unknown inputs: " + ", ".join(sorted(unknown)))
    for name in args.names:
        row = entries[name]
        with tempfile.TemporaryDirectory() as tmp:
            if args.download:
                cached = Path(tmp) / name
                with urlopen(Request(row["url"], headers={"User-Agent": "graph-inference-reproduction"}), timeout=90) as response, cached.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            else:
                cached = args.from_dir / name
            if digest(cached) != row["sha256"]:
                raise SystemExit(f"SHA-256 mismatch for {name}. No input was installed.")
            for item in row["destinations"]:
                dest = ROOT / item
                if dest.exists():
                    if digest(dest) != row["sha256"]:
                        raise SystemExit(f"Refusing to replace existing input {item}")
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, dest)
            print(f"Verified {name} and prepared {len(row['destinations'])} input location(s)")

if __name__ == "__main__":
    main()
