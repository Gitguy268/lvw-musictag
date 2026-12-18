"""Write CREDITS.csv: artist, title and licence of every FMA track used for training (CC BY needs credit).

python scripts/credits.py   (reads data/fma_manifest.jsonl, made by scripts/fma_manifest.py)
"""
import csv, json

rows = sorted(map(json.loads, open('data/fma_manifest.jsonl')), key=lambda r: int(r['id']))
with open('CREDITS.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['fma_track_id', 'artist', 'title', 'licence_url', 'source'])
    for r in rows:
        assert r['license_url'] and r['artist'] and r['title'], r['id']
        w.writerow([r['id'], r['artist'].strip(), r['title'].strip(), r['license_url'], 'Free Music Archive (FMA dataset, Defferrard et al. 2017)'])
print(len(rows), 'tracks')
