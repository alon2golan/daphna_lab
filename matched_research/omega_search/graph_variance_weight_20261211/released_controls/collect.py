"""Append verified original-draw control cells to the previously recovered paper archive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FRESH = {"asym20", "asym30", "asym40", "asym50"}
BANKS = {"simclr", "imagenet50"}
BUDGETS = set(range(100,1401,100))
HEAD = {100,400,800,1400}


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extend_if_verified(path, data, audit):
    bank, case = path.parent.name, path.stem
    full_path = HERE / "full_exports" / bank / path.name
    receipt = full_path.with_suffix(".json")
    if not receipt.is_file():
        return data, False
    proof = json.loads(receipt.read_text())
    assert proof["bank"] == bank and proof["condition"] == case
    assert proof["order_sha256"] == audit["order_sha256"]
    assert proof["original_14_readouts_sha256"] == file_digest(path)
    assert file_digest(full_path) == proof["full_export_sha256"]
    assert set(proof["reused_native"]) == HEAD and set(proof["added_native"]) == BUDGETS - HEAD
    expanded = pd.read_csv(full_path).sort_values("budget").reset_index(drop=True)
    source = data.sort_values("budget").reset_index(drop=True)
    frozen = [k for k in source.columns if k not in ("mlp", "native_provenance")]
    assert set(expanded.columns) == set(source.columns)
    pd.testing.assert_frame_equal(expanded[frozen], source[frozen], check_exact=True)
    assert expanded.mlp.between(0,100).all() and expanded.native_provenance.notna().all()
    preserved = source.budget.isin(HEAD)
    pd.testing.assert_frame_equal(expanded.loc[preserved], source.loc[preserved], check_exact=True)
    for stage, expected, tag in [("original", HEAD, "original_four_native_sha256"),
                                 ("complete", BUDGETS, "filled_native_sha256")]:
        raw = HERE / "head_proofs" / stage / bank / "output" / f"{case}_released_uherding.csv"
        assert file_digest(raw) == proof[tag]
        rows = pd.read_csv(raw).set_index("budget").sort_index()
        assert set(rows.index) == expected and rows.index.is_unique
        other = expanded.set_index("budget").loc[rows.index]
        for key in ("bank", "condition", "method", "seed", "annotation_sha256", "membership_key", "mlp"):
            pd.testing.assert_series_equal(rows[key], other[key], check_exact=True)
        pd.testing.assert_series_equal(rows.provenance, other.native_provenance, check_names=False)
    return expanded, True


def collect(complete,full_native=False):
    previous = pd.read_csv(HERE / 'accuracy.csv')
    archive = previous[~previous.condition.isin(FRESH)]
    assert len(archive) == 154 and archive.one_nn.notna().all() and archive.mlp.notna().all()
    table = pd.read_csv(HERE.parent/'archive_native.csv')
    hashes = table.groupby(['bank','condition']).annotation_sha256.agg('unique')
    pieces=[archive]; seen=set(); extended=set()
    for path in sorted((HERE/'exports').glob('*/*.csv')):
        bank,case=path.parent.name,path.stem
        if case not in FRESH: continue
        assert bank in BANKS
        audit=json.loads(path.with_suffix('.json').read_text())
        data=pd.read_csv(path)
        assert len(data)==14 and set(data.budget)==BUDGETS
        assert len(audit['history_sha256'])==14 and audit['first100_equals_released_clean']
        assert data.bank.eq(bank).all() and data.condition.eq(case).all() and data.seed.eq(0).all()
        assert data.order_sha256.eq(audit['order_sha256']).all()
        assert data.annotation_sha256.eq(audit['annotation_sha256']).all()
        assert list(hashes.loc[bank,case])==[audit['annotation_sha256']]
        assert data.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        assert data.one_nn.between(0,100).all() and data.mlp.dropna().between(0,100).all()
        assert set(data.loc[data.mlp.notna(),'budget'])==HEAD
        np.testing.assert_allclose(100*data.one_nn_correct/data.test_count,data.one_nn,atol=1e-6)
        data, done = extend_if_verified(path, data, audit)
        if done: extended.add((bank,case))
        seen.add((bank,case));pieces.append(data)
    if complete:
        assert seen=={(b,c) for b in BANKS for c in FRESH}, f'Incomplete original asymmetric trajectories: {seen}'
    if full_native:
        assert extended=={(b,c) for b in BANKS for c in FRESH}, f'Incomplete 14-budget native trajectories: {extended}'
    result=pd.concat(pieces,ignore_index=True).sort_values(['bank','condition','budget'])
    assert not result.duplicated(['bank','condition','budget']).any()
    index=['bank','method','condition','budget','seed']
    before=previous.set_index(index)
    after=result.set_index(index).loc[before.index]
    for key in ('annotation_sha256','membership_key','order_sha256'):
        assert before[key].equals(after[key]), f"Changed archived {key}"
    for metric in ('mlp','one_nn'):
        keep=before[metric].notna()
        np.testing.assert_allclose(after.loc[keep,metric],before.loc[keep,metric],atol=1e-6,rtol=0)
    result.to_csv(HERE/'accuracy.pending',index=False,float_format='%.6f')
    (HERE/'accuracy.pending').replace(HERE/'accuracy.csv')
    summary=(result.groupby(['bank','condition']).agg(budgets=('budget','size'),mlp_budgets=('mlp','count'),
        mean_mlp=('mlp','mean'),mean_one_nn=('one_nn','mean')).reset_index())
    tmp=HERE/'available_summary.pending';summary.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(HERE/'available_summary.csv')
    print(f'{len(result)} 1NN, {result.mlp.notna().sum()} native MLP, {len(seen)}/8 released trajectories, {len(extended)}/8 full native overlays')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--complete',action='store_true')
    p.add_argument('--full-native',action='store_true')
    options=p.parse_args()
    collect(options.complete,options.full_native)
