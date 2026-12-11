import csv
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent
rates={"sym20","sym30","sym40","sym50"}
banks={"byol","simclr","imagenet50"}
draws={2026121201,2026121202}
rows={}
for path in sorted((ROOT/"fresh").glob("*/*/output/*.csv")):
    bank=path.parents[1].name;draw=int(path.parents[2].name)
    assert bank in banks and draw in draws
    for r in csv.DictReader(path.open()):
        assert (r["bank"],int(r["seed"]))==(bank,0) and r["method"] in {"released_uherding","uherding"}
        budget=int(r["budget"]); c=r["condition"]
        assert budget in (200,400,800,1400) and c in rates
        assert len(r["membership_key"])==64 and 0<=float(r["mlp"])<=100
        cert=ROOT.parent/"prototype_maxherding_20261211"/"confirmation"/str(draw)/bank/"manifest.json"
        if cert.exists():assert r["annotation_sha256"]==json.loads(cert.read_text())["annotations"][c]
        if bank=="imagenet50":assert r["annotation_sha256"]==json.loads((ROOT/"image_draws.json").read_text())[str(draw)][c]["full_sha256"]
        r["draw"]=draw
        key=bank,draw,c,r["method"],budget;assert key not in rows;rows[key]=r
if rows:
    dst=ROOT/"fresh_accuracy.csv";tmp=dst.with_suffix(".pending")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=("bank","draw","method","condition","budget","seed","annotation_sha256","mlp","membership_key","provenance"));writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    tmp.replace(dst)
print("Fresh native cells",len(rows))
