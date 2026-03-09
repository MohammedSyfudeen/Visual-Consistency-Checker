#!/usr/bin/env python3
"""
Validate data/captions.csv and images/ folder.
Reports missing images, images with no caption, duplicate CSV entries.

Usage:
  python scripts/validate_dataset.py [--data DATA_DIR]
"""
from pathlib import Path
import csv
import argparse
from collections import Counter


def load_csv(path: Path):
    rows=[]
    with path.open(encoding='utf8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data', help='Path to data directory')
    args = p.parse_args()

    data_dir = Path(args.data)
    csv_path = data_dir / 'captions.csv'
    images_dir = data_dir / 'images'

    if not csv_path.exists():
        print('ERROR: captions.csv not found at', csv_path)
        return 1

    rows = load_csv(csv_path)
    csv_filenames = [r['image_filename'].replace('\\','/').lstrip('./') for r in rows]

    # Missing files referenced by CSV
    missing = [fn for fn in csv_filenames if not (Path('.')/fn).exists()]
    if missing:
        print('Missing files referenced by CSV:', len(missing))
        for m in missing[:50]:
            print('  ', m)
    else:
        print('No missing files referenced by CSV.')

    # Images without captions
    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')])
    image_paths = [f'images/{n.name}' for n in image_files]
    no_caption = [p for p in image_paths if p not in csv_filenames]
    if no_caption:
        print('Images present with no CSV row:', len(no_caption))
        for pth in no_caption[:50]:
            print('  ', pth)
    else:
        print('All images have a CSV row.')

    # Duplicates
    c = Counter(csv_filenames)
    dups = [k for k,v in c.items() if v>1]
    if dups:
        print('Duplicate CSV entries:', len(dups))
        for d in dups[:50]:
            print('  ', d)
    else:
        print('No duplicate CSV entries.')

    print('\nValidation complete.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
