"""Download and unpack the ISSIA videos (skipped when DATA_URL is empty).

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
import urllib.request, zipfile
from pathlib import Path

VID = {'.mp4', '.avi', '.mov', '.mkv', '.mpg'}
d = Path(VIDEO_DIR)
if DATA_URL and not (d.exists() and any(p.suffix.lower() in VID for p in d.rglob('*'))):
    d.mkdir(parents=True, exist_ok=True)
    z = d / 'videos.zip'
    req = urllib.request.Request(DATA_URL, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(z, 'wb') as o:
        while b := r.read(1 << 20):
            o.write(b)
    assert zipfile.is_zipfile(
        z
    ), 'The download is not a zip file. Check that Internet is On, or open the data page and upload the zip yourself.'
    with zipfile.ZipFile(z) as q:
        q.extractall(d)
    z.unlink()
print(*[f'{p.name}  {p.stat().st_size/1e6:.0f} MB' for p in sorted(d.rglob('*')) if p.is_file()], sep='\n')
