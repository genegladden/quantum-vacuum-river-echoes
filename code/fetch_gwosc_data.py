#!/usr/bin/env python3
"""
Download the public GWOSC strain files used by the LIGO echo analyses
====================================================================
Author: Gene Eliot Gladden

The 4096 s archival strain files (about 120-175 MB each, about 4.6 GB in total
for the 14 candidate events) are not bundled with this repository. This script
downloads any missing 32 s or 4096 s GWOSC files listed in
data/gwosc_candidates.json into the data/ folder next to this script and checks
every file against the SHA-256 checksum recorded in data/gwosc_manifest.json.

Usage:
  python3 fetch_gwosc_data.py            # download missing 32 s and 4096 s files
  python3 fetch_gwosc_data.py --check    # only verify files already present
  python3 fetch_gwosc_data.py --events GW150914 GW170814
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KEYS = ("h1_32", "l1_32", "h1_4096", "l1_4096")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser(description="Fetch and verify public GWOSC strain files.")
    ap.add_argument("--check", action="store_true", help="verify existing files only, do not download")
    ap.add_argument("--events", nargs="*", help="restrict to these event names")
    args = ap.parse_args()

    with open(os.path.join(DATA_DIR, "gwosc_candidates.json")) as f:
        candidates = json.load(f)
    with open(os.path.join(DATA_DIR, "gwosc_manifest.json")) as f:
        manifest = json.load(f)

    os.makedirs(DATA_DIR, exist_ok=True)
    ok = bad = missing = downloaded = 0
    for ev in candidates:
        name = ev["name"]
        if args.events and name not in args.events:
            continue
        for key in KEYS:
            info = manifest[name][key]
            fname = info["file"]
            path = os.path.join(DATA_DIR, fname)
            if not os.path.isfile(path):
                if args.check:
                    print(f"MISSING   {name:16s} {fname}")
                    missing += 1
                    continue
                print(f"DOWNLOAD  {name:16s} {fname}")
                try:
                    download(ev[key + "_url"], path)
                except Exception as exc:  # network failure
                    print(f"FAILED    {name:16s} {fname}: {exc}")
                    bad += 1
                    continue
                downloaded += 1
            digest = sha256_file(path)
            if digest == info["sha256"]:
                print(f"OK        {name:16s} {fname}")
                ok += 1
            else:
                print(f"BAD SHA   {name:16s} {fname}: got {digest}, expected {info['sha256']}")
                bad += 1

    print(f"\nVerified OK: {ok}; downloaded: {downloaded}; missing: {missing}; failed or mismatched: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
