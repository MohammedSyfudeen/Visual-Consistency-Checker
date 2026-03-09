#!/usr/bin/env python3
"""
Convert COCO-format captions JSON (e.g. captions_val2014.json) into data/captions.csv

Usage:
  python scripts/coco_to_captions.py --coco images/captions_val2014.json --out data/captions.csv --images_dir data/images

Behavior:
- Reads COCO JSON with keys 'images' and 'annotations'.
- Maps image id -> file_name and groups captions by image id.
- Writes CSV with columns: image_filename,caption
- By default, multiple captions for an image are joined with ' || '. Use --first to only keep the first caption.
"""
import argparse
import json
from pathlib import Path
import csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coco', required=True, help='Path to COCO captions JSON')
    ap.add_argument('--out', default='data/captions.csv', help='Output CSV path')
    ap.add_argument('--images_dir', default='data/images', help='Where images live (used to optionally check existence)')
    ap.add_argument('--first', action='store_true', help='Keep only the first caption per image (default: join all with " || ")')
    args = ap.parse_args()

    coco_path = Path(args.coco)
    out_path = Path(args.out)
    images_dir = Path(args.images_dir)

    if not coco_path.exists():
        print('COCO file not found:', coco_path)
        raise SystemExit(1)

    data = json.loads(coco_path.read_text(encoding='utf8'))
    images = data.get('images', [])
    anns = data.get('annotations', [])

    id2file = {int(img['id']): img['file_name'] for img in images}

    # collect captions per image id
    captions = {}
    for ann in anns:
        img_id = int(ann.get('image_id'))
        cap = ann.get('caption') or ann.get('text') or ''
        if not cap:
            continue
        captions.setdefault(img_id, []).append(cap.strip())

    # prepare rows
    rows = []
    for img_id, file_name in id2file.items():
        caps = captions.get(img_id, [])
        if not caps:
            # still include with empty caption so user can fill later
            rows.append((f'images/{file_name}', ''))
            continue
        if args.first:
            final = caps[0]
        else:
            final = ' || '.join(caps)
        rows.append((f'images/{file_name}', final))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_filename','caption'])
        for img, cap in rows:
            writer.writerow([img, cap])

    # brief checks
    missing = [r for r in rows if not (images_dir / Path(r[0]).name).exists()]
    print(f'Wrote {len(rows)} rows to {out_path}')
    if missing:
        print(f'Warning: {len(missing)} referenced images not found under {images_dir} (examples below)')
        for m in missing[:10]:
            print('  ', m[0])
    else:
        print('All referenced images found under', images_dir)

if __name__ == '__main__':
    main()
