"""FMA tracks we may train on: licence URL is CC BY (any version/port) or CC0, 30 s to 15 min long.
Writes data/fma_manifest.jsonl (id, url, licence, credit fields, genres)."""
import json, pandas as pd
r = pd.read_csv('raw/fma/metadata/raw_tracks.csv', index_col=0)
t = pd.read_csv('raw/fma/metadata/tracks.csv', index_col=0, header=[0, 1])
u = r.license_url.fillna('')
keep = u.str.contains(r'creativecommons\.org/licenses/by/\d|creativecommons\.org/publicdomain/zero/')
def sec(s):
    try: return sum(int(v) * 60 ** i for i, v in enumerate(reversed(str(s).split(':'))))
    except ValueError: return -1
with open('data/fma_manifest.jsonl', 'w') as f:
    for tid, row in r[keep].iterrows():
        d = sec(row.track_duration)
        if not 30 <= d <= 900: continue
        assert 'creativecommons.org/licenses/by/' in row.license_url or 'publicdomain/zero' in row.license_url
        rec = dict(
            id=int(tid), file=row.track_file, sec=d, license=row.license_title, license_url=row.license_url,
            title=row.track_title, artist=row.artist_name, album=row.album_title, track_url=row.track_url,
            genre_top=t.loc[tid, ('track', 'genre_top')] if tid in t.index else None,
            genres_all=json.loads(t.loc[tid, ('track', 'genres_all')]) if tid in t.index else [],
        )
        f.write(json.dumps({k: (None if v != v else v) for k, v in rec.items()}, default=str, allow_nan=False) + '\n')
