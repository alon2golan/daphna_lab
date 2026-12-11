"""Move only the six aborted, empty pre-fix native cache entries into quarantine."""
import fcntl
import re
from pathlib import Path
r=Path(__file__).resolve().parent
for bank in ("byol","simclr"):
    cache=r/bank/"model_cache"; found=[]
    for d in cache.iterdir():
        if not d.is_dir() or not re.fullmatch(r"[0-9a-f]{64}",d.name):continue
        items=list(d.iterdir())
        if len(items)!=1:continue
        log=items[0]
        if log.name!="training.jsonl" or log.stat().st_size or log.stat().st_mtime>=(r/"job.sh").stat().st_mtime:continue
        found.append(d)
    if not found:continue
    assert len(found)==3,(bank,found)
    dest=r/bank/"incomplete_before_socket_fix";dest.mkdir(exist_ok=True)
    for d in found:
        with d.with_suffix(".lock").open("r+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not (d/"result.json").exists() and not (dest/d.name).exists()
            d.rename(dest/d.name);print(bank,d.name)
