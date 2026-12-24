"""Check the downloaded GestureDrive ZIP before extraction."""
import argparse
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "benchmarks" / "SHA256SUMS.txt"
    expected, filename = manifest.read_text(encoding="utf8").split()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=root)
    archive = parser.parse_args().directory / filename
    if not archive.is_file():
        parser.error(f"Missing {archive}")
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch for {filename}")
    print(f"OK  {filename}  {actual}")


if __name__ == "__main__":
    main()
