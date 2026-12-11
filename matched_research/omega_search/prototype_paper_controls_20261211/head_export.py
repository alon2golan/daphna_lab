import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rows={}
for data in sorted((ROOT/"heads").glob("*/*/*.csv")):
    subset=list(csv.DictReader(data.open()));assert {int(a["budget"]) for a in subset}==set(range(100,1401,100)) and len(subset)==14
    for r in subset:
        assert (r["draw"],r["bank"])==(data.parents[1].name,data.parent.name)
        key=(r["bank"],int(r["draw"]),r["method"],r["condition"],int(r["budget"]));assert key not in rows
        rows[key]=r
if rows:
    p=ROOT/"fresh_common_heads.csv";tmp=p.with_suffix(".pending")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))));w.writeheader();w.writerows(rows[k] for k in sorted(rows))
    tmp.replace(p)
print("Common-head rows",len(rows))
