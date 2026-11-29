"""Aggregate completed paired split-JS cells after validating their budgets and deltas."""
import argparse
import csv
from pathlib import Path


def collect(root,output,fixed):
    keys = ([('fixed',c) for c in ('clean','cifar100n')] if fixed else
            [(str(s),c) for s in (20261215,20261216) for c in ('sym30','sym40','sym50')])
    combined=[]
    for seed,c in keys:
        with (root/seed/c/'paired.csv').open() as stream:
            group=list(csv.DictReader(stream))
        if [int(r['budget']) for r in group]!=list(range(100,2001,100)):
            raise ValueError(f'Incomplete: {seed}, {c}')
        for r in group:
            if (r['seed'],r['condition'])!=(seed,c):
                raise ValueError('Unexpected seed or condition')
            for ref in ('broadcast_js','maxherding','risk_only'):
                if abs(float(r['split_js'])-float(r[ref])-float(r['vs_'+ref+'_pp']))>1e-6:
                    raise ValueError('Paired delta mismatch')
        combined.extend(group)
    with output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=combined[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(combined)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--fixed',action='store_true')
    args=p.parse_args()
    collect(args.root,args.output,args.fixed)
