"""List and download NWB files from a DANDI dandiset into data/raw/dandi/<id>/.

Always list first so you can see file sizes before pulling anything.

Examples:
    python scripts/download_dandi.py 000732 --list
    python scripts/download_dandi.py 000732 --smallest 1
    python scripts/download_dandi.py 000732 --match sub-01
    python scripts/download_dandi.py 001603 --smallest 3 --max-gb 20
    python scripts/download_dandi.py 001603 --match sub-HO --exclude _ecephys   # spike files only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dandi.dandiapi import DandiAPIClient

RAW_DIR = Path("data/raw/dandi")


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dandiset_id", help="e.g. 000732")
    p.add_argument("--version", default=None, help="Version to use (default: latest published, else draft)")
    p.add_argument("--list", action="store_true", help="List .nwb files with sizes and exit")
    p.add_argument("--smallest", type=int, default=0, help="Download the N smallest .nwb files")
    p.add_argument("--match", default=None, help="Download files whose path contains this string")
    p.add_argument("--exclude", action="append", default=[], help="Skip files whose path contains this string (repeatable)")
    p.add_argument("--max-gb", type=float, default=10.0, help="Refuse to download more than this total (default 10)")
    args = p.parse_args()

    with DandiAPIClient() as client:
        ds = client.get_dandiset(args.dandiset_id, args.version)
        assets = sorted(
            (a for a in ds.get_assets()
             if a.path.endswith(".nwb") and not any(x in a.path for x in args.exclude)),
            key=lambda a: a.size,
        )
        total = sum(a.size for a in assets)
        print(f"DANDI:{args.dandiset_id} (version {ds.version_id}): {len(assets)} NWB files, {fmt_size(total)} total\n")

        if args.list or not (args.smallest or args.match):
            for a in assets:
                print(f"  {fmt_size(a.size):>10}  {a.path}")
            if not args.list:
                print("\nNothing downloaded. Use --smallest N or --match TEXT to pick files.")
            return

        chosen = assets[: args.smallest] if args.smallest else [a for a in assets if args.match in a.path]
        if not chosen:
            sys.exit("No files matched.")
        chosen_total = sum(a.size for a in chosen)
        if chosen_total > args.max_gb * 1024**3:
            sys.exit(f"Selection is {fmt_size(chosen_total)}, above --max-gb {args.max_gb}. Raise the limit if you mean it.")

        out_root = RAW_DIR / args.dandiset_id
        print(f"Downloading {len(chosen)} file(s), {fmt_size(chosen_total)} -> {out_root}/")
        for a in chosen:
            dest = out_root / a.path
            if dest.exists() and dest.stat().st_size == a.size:
                print(f"  skip (already have) {a.path}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {fmt_size(a.size):>10}  {a.path}")
            a.download(dest)
        print("Done.")


if __name__ == "__main__":
    main()
