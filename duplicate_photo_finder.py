"""
Duplicate Photo Finder
======================
Finds exact and near-duplicate images using MD5 + perceptual hashing.
No scipy dependency — works on Python 3.14.

Install:
    pip install Pillow opencv-python

Usage:
    python duplicate_photo_finder.py C:\\Users\\DELL\\Pictures
    python duplicate_photo_finder.py C:\\Users\\DELL\\Pictures --threshold 10
    python duplicate_photo_finder.py C:\\Users\\DELL\\Pictures --move-to C:\\Duplicates
    python duplicate_photo_finder.py C:\\Users\\DELL\\Pictures --delete
"""

import os
import hashlib
import argparse
import shutil
from pathlib import Path
from collections import defaultdict

try:
    from PIL import Image
except ImportError:
    print("Missing Pillow. Run:  pip install Pillow")
    exit(1)

try:
    import cv2
    import numpy as np
except ImportError:
    print("Missing OpenCV. Run:  pip install opencv-python")
    exit(1)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}


# ── Hashing ────────────────────────────────────────────────────────────────────

def md5_hash(filepath):
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(filepath, hash_size=16):
    """
    Classic pHash using DCT (no external hash library needed).
    Returns a binary string fingerprint of the image's visual structure.
    """
    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (hash_size * 4, hash_size * 4),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(img)
    dct_low = dct[:hash_size, :hash_size]
    median = np.median(dct_low)
    return "".join("1" if v > median else "0" for v in dct_low.flatten())


def hamming_distance(h1, h2):
    return sum(a != b for a, b in zip(h1, h2))


# ── Scanning ───────────────────────────────────────────────────────────────────

def find_images(folder):
    return [
        p for p in Path(folder).rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()
    ]


def find_exact_duplicates(images):
    hash_map = defaultdict(list)
    for path in images:
        hash_map[md5_hash(path)].append(path)
    return {h: paths for h, paths in hash_map.items() if len(paths) > 1}


def find_near_duplicates(images, threshold=10):
    print(f"  Computing perceptual hashes for {len(images)} image(s)...")
    hashes = []
    for path in images:
        ph = perceptual_hash(path)
        if ph:
            hashes.append((path, ph))

    groups, used = [], set()
    for i, (path_a, hash_a) in enumerate(hashes):
        if path_a in used:
            continue
        group = [path_a]
        for j, (path_b, hash_b) in enumerate(hashes):
            if i != j and path_b not in used:
                if hamming_distance(hash_a, hash_b) <= threshold:
                    group.append(path_b)
                    used.add(path_b)
        if len(group) > 1:
            used.add(path_a)
            groups.append(group)
    return groups


# ── Reporting ──────────────────────────────────────────────────────────────────

def fmt_size(b):
    for unit in ["B", "KB", "MB", "GB"]:
        if b < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} TB"


def print_report(exact_groups, near_groups):
    wasted, total_dupes = 0, 0

    print("\n" + "=" * 58)
    print("  DUPLICATE PHOTO FINDER — RESULTS")
    print("=" * 58)

    print(f"\n[EXACT DUPLICATES] — {len(exact_groups)} group(s)")
    print("-" * 58)
    for i, (_, paths) in enumerate(exact_groups.items(), 1):
        sizes = [os.path.getsize(p) for p in paths]
        wasted += sum(sizes[1:])
        total_dupes += len(paths) - 1
        print(f"\n  Group {i}  ({fmt_size(sizes[0])} each):")
        for j, p in enumerate(paths):
            print(f"    {'KEEP' if j == 0 else 'DUPE'}  {p}")

    print(f"\n[NEAR DUPLICATES]  — {len(near_groups)} group(s)  (visually similar)")
    print("-" * 58)
    for i, paths in enumerate(near_groups, 1):
        print(f"\n  Group {i}:")
        for j, p in enumerate(paths):
            print(f"    {'KEEP' if j == 0 else 'DUPE'}  {p}  ({fmt_size(os.path.getsize(p))})")

    print("\n" + "=" * 58)
    print(f"  Duplicate files found : {total_dupes}")
    print(f"  Reclaimable space     : {fmt_size(wasted)}")
    print("=" * 58 + "\n")


def get_duplicates(exact_groups, near_groups):
    out = []
    for paths in exact_groups.values():
        out.extend(paths[1:])
    for paths in near_groups:
        out.extend(paths[1:])
    return out


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Find duplicate photos.")
    parser.add_argument("folder", help="Folder to scan")
    parser.add_argument("--threshold", type=int, default=10,
                        help="Similarity threshold for near-duplicates (default 10, lower = stricter)")
    parser.add_argument("--delete", action="store_true",
                        help="Delete duplicates (keeps one per group)")
    parser.add_argument("--move-to", metavar="DEST",
                        help="Move duplicates to this folder")
    parser.add_argument("--exact-only", action="store_true",
                        help="Skip perceptual hashing (faster)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        print(f"Error: '{folder}' does not exist.")
        return

    print(f"\nScanning: {folder}")
    images = find_images(folder)
    print(f"Found {len(images)} image(s).\n")
    if not images:
        return

    print("  Computing MD5 hashes...")
    exact_groups = find_exact_duplicates(images)

    near_groups = []
    if not args.exact_only:
        exact_dupes = {p for paths in exact_groups.values() for p in paths[1:]}
        remaining = [p for p in images if p not in exact_dupes]
        near_groups = find_near_duplicates(remaining, args.threshold)

    print_report(exact_groups, near_groups)

    duplicates = get_duplicates(exact_groups, near_groups)
    if not duplicates:
        print("No duplicates to act on.")
        return

    if args.delete:
        confirm = input(f"Permanently delete {len(duplicates)} file(s)? [y/N]: ").strip().lower()
        if confirm == "y":
            for p in duplicates:
                os.remove(p)
                print(f"  Deleted: {p}")
            print(f"\nDone. {len(duplicates)} file(s) deleted.")
        else:
            print("Aborted.")

    elif args.move_to:
        dest = Path(args.move_to)
        dest.mkdir(parents=True, exist_ok=True)
        for p in duplicates:
            target = dest / p.name
            if target.exists():
                target = dest / (p.stem + "_" + p.parent.name + p.suffix)
            shutil.move(str(p), str(target))
            print(f"  Moved: {p}  →  {target}")
        print(f"\nDone. {len(duplicates)} file(s) moved to '{dest}'.")

    else:
        print("Tip: add --delete or --move-to <folder> to act on duplicates.\n")


if __name__ == "__main__":
    main()
