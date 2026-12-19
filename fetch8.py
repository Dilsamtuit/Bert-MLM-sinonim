import fetch,json,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=fetch.ROOT
manifest=root/'8gb.json'
ROOT=Path(__file__).parent
root.mkdir(exist_ok=True,parents=True)
manifest=ROOT/'digitaluz_manifest.json'
fetch.revision,items=json.loads(manifest.read_text())
print(len(items),sum(x[1] for x in items),flush=True)
with ThreadPoolExecutor(5) as pool:list(pool.map(fetch.fetch,items))
print("verified",flush=True)
