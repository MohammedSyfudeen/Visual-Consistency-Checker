#!/usr/bin/env python3
"""
Import images and text files into the project's data/ folder and produce/merge captions.csv.

Usage:
  python scripts/import_texts_and_images.py --images "C:/path/to/images" --texts "C:/path/to/texts" \
      [--dest "./data"] [--merge]

- Copies image files (jpg/jpeg/png) from --images into DEST/images (non-recursive by default, use --recursive)
- Reads text files (.txt) from --texts and matches them to image base names (image_001.jpg <-> image_001.txt)
- Writes `captions.csv` with rows: image_filename,caption
- If --merge is set and a captions.csv exists, existing captions are preserved unless overwritten by --overwrite
"""
import argparse
from pathlib import Path
import shutil
import csv
import sys

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
TXT_EXTS = {'.txt'}


def find_files(root: Path, exts, recursive=False):
    if not root.exists():
        return []
    if recursive:
        return [p for p in root.rglob('*') if p.suffix.lower() in exts]
    else:
        return [p for p in root.iterdir() if p.suffix.lower() in exts]


def load_existing_captions(csv_path: Path):
    if not csv_path.exists():
        return {}
    out = {}
    with csv_path.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            key = r.get('image_filename')
            if key:
                out[key.replace('\\','/')] = r.get('caption','')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True, help='Source images directory')
    p.add_argument('--texts', required=True, help='Source text files directory')
    p.add_argument('--dest', default='data', help='Destination data directory (default: data)')
    p.add_argument('--recursive', action='store_true', help='Search source dirs recursively')
    p.add_argument('--merge', action='store_true', help='Merge with existing captions.csv (preserve existing captions)')
    p.add_argument('--overwrite', action='store_true', help='When merging, overwrite existing captions with text files')
    args = p.parse_args()

    src_images = Path(args.images)
    src_texts = Path(args.texts)
    dest = Path(args.dest)
    dest_images = dest / 'images'
    dest.mkdir(parents=True, exist_ok=True)
    dest_images.mkdir(parents=True, exist_ok=True)

    print('Scanning images in', src_images)
    image_files = find_files(src_images, IMG_EXTS, recursive=args.recursive)
    print(f'Found {len(image_files)} image files')

    print('Scanning text files in', src_texts)
    text_files = find_files(src_texts, TXT_EXTS, recursive=args.recursive)
    print(f'Found {len(text_files)} text files')

    # map text basename -> text content
    texts = {}
    for t in text_files:
        key = t.stem  # base name without suffix
        try:
            texts[key] = t.read_text(encoding='utf8')
        except Exception as e:
            print('Warning: failed to read', t, e)

    # copy images and prepare csv rows
    rows = []
    for img in sorted(image_files):
        dest_name = img.name
        dest_path = dest_images / dest_name
        try:
            shutil.copy2(img, dest_path)
        except Exception as e:
            print('Warning: failed to copy', img, '->', dest_path, e)
        base = img.stem
        caption = texts.get(base, '')
        rows.append((f'images/{dest_name}', caption))

    csv_path = dest / 'captions.csv'

    if args.merge:
        existing = load_existing_captions(csv_path)
    else:
        existing = {}

    # merge logic: prefer existing unless overwrite is True
    merged = {}
    for img_path, caption in rows:
        if img_path in existing and not args.overwrite:
            merged[img_path] = existing[img_path]
        else:
            merged[img_path] = caption

    # also keep any existing entries that point to images not present (to avoid data loss)
    if args.merge:
        for k, v in existing.items():
            if k not in merged:
                merged[k] = v

    print('Writing captions to', csv_path)
    with csv_path.open('w', encoding='utf8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_filename','caption'])
        for k, v in sorted(merged.items()):
            writer.writerow([k, v])

    # summary
    missing_texts = [img for img,cap in rows if not cap]
    extra_texts = [k for k in texts.keys() if f'images/{k}' not in [r[0] for r in rows]]
    print('Summary:')
    print('  images copied:', len(rows))
    print('  images without text:', len(missing_texts))
    if missing_texts:
        print('   Examples (first 10):', missing_texts[:10])
    print('  text files without matching image base name:', len(extra_texts))
    if extra_texts:
        print('   Examples (first 10):', extra_texts[:10])

    print('Done.')

if __name__ == '__main__':
    main()
