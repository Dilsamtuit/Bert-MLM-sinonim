"""Download a spread of complete shards within 2 decimal GB."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import requests
from corpus import DATA, SOURCE

ROOT = DATA / "shards"
LIMIT = 2_000_000_000


def fetch(item):
    name, size, digest = item
    path = ROOT / Path(name).name
    partial = path.with_suffix(".part")
    for attempt in range(5):
        try:
            if not path.exists():
                offset = partial.stat().st_size if partial.exists() else 0
                url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{revision}/{name}"
                with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                                  stream=True, timeout=90) as r:
                    r.raise_for_status()
                    with partial.open("ab" if r.status_code == 206 else "wb") as out:
                        for chunk in r.iter_content(1024*1024):
                            out.write(chunk)
                if partial.stat().st_size != size:
                    raise IOError("Incomplete shard")
                partial.replace(path)
            with path.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest() != digest:
                    path.rename(path.with_suffix(".bad"))
                    raise IOError("Checksum mismatch")
            print(path.name, size, flush=True)
            return
        except (requests.RequestException, IOError) as e:
            print(path.name, type(e).__name__, flush=True)
            if attempt == 4:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    manifest = ROOT/"manifest.json"
    if not manifest.exists():
        response = requests.get(f"https://huggingface.co/api/datasets/{SOURCE}?blobs=true", timeout=60)
        response.raise_for_status()
        info = response.json()
        files = [(s["rfilename"], s["size"], s["lfs"]["sha256"])
                 for s in info["siblings"] if s["rfilename"].endswith(".parquet")]
        chosen = []
        # Spread initial selections over the source-ordered corpus.
        count = max(1, int(LIMIT * len(files) / sum(s for _,s,_ in files)))
        for item in [files[int((i+.5)*len(files)/count)] for i in range(count)] + sorted(files,key=lambda x:-x[1]):
            if item not in chosen and sum(s for _,s,_ in chosen)+item[1] <= LIMIT:
                chosen.append(item)
        assert chosen
        manifest.write_text(json.dumps([info["sha"],chosen]),encoding="utf8")
    revision, items = json.loads(manifest.read_text(encoding="utf8"))
    print(revision, len(items), sum(s for _,s,_ in items), flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, items))
