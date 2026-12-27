"""Fetch the four public research archives locally after reviewing the source terms."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .sources import ARCHIVES, verify


def fetch(folder, name):
    url = ARCHIVES[name][0]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / url.rsplit("/", 1)[-1]
    if dest.exists():
        return verify(folder, name)
    with TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch) / dest.name
        with urlopen(url, timeout=120) as src, path.open("xb") as out:
            while chunk := src.read(1024 * 1024):
                if out.tell() + len(chunk) > 64 * 1024 * 1024:
                    raise ValueError("Unexpected archive size")
                out.write(chunk)
        verify(scratch, name)
        dest.hardlink_to(path)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for name in ARCHIVES:
        print("Verified", fetch(args.folder, name), flush=True)
