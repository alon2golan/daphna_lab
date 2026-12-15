"""Emit only completed, aligned pairs. No image features or unobserved labels leave the cluster."""
import csv
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent


def read_pairs(bank,case,radius,required=False):
    base=HERE/f'r{round(float(radius)*100):02d}'/bank
    controls,candidates=[base/m/'scores'/f'{case}.csv' for m in ('unit','discount')]
    if not required and not candidates.exists():return []
    panels=[]
    for file in (controls,candidates):
        with file.open() as f:rows=list(csv.DictReader(f))
        assert [int(r['budget']) for r in rows]==list(range(100,1401,100))
        panels.append(rows)
    output=[]
    for left,right in zip(*panels):
        assert left['method']=='unit' and right['method']=='discount'
        assert all(left[k]==right[k] for k in ('annotation_sha256','budget','seed','test_count'))
        b=int(left['budget'])
        if b==100:
            assert left['selected_hash']==right['selected_hash'] and left['mask_hash']==right['mask_hash']
        for r in (left,right):
            assert r['bank']==bank and r['condition']==case and float(r['radius'])==float(radius)
            assert int(r['seed'])==0 and 0<int(r['kept'])<=b
            assert 0<=float(r['npc_linear'])<=100 and 0<=float(r['one_nn'])<=100
            output.append(r)
    return output


if __name__=='__main__':
    if sys.argv[1:]:
        print('Verified',len(read_pairs(*sys.argv[1:],required=True)),'scores')
    else:
        rows=[]
        for task in (HERE/'tasks.txt').read_text().splitlines():
            rows.extend(read_pairs(*task.split()))
        print(json.dumps(rows))
