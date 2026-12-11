"""Full own-history acquisitions using the archived U-Herding classifier and geometry."""
import sys
import hashlib
import json
from pathlib import Path

import numpy as np
import grid
from mean_update_weights import weights

ROOT=Path(__file__).resolve().parent
SOURCE=grid.ROOT
C=("clean","sym20","sym30","sym40","sym50")
B=(200,400,800,1400)
ARMS=("expected_change","class_count")
PIN="9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"


def acquire(index):
    c, arm = C[index // 2], ARMS[index % 2]
    eligible=np.load(SOURCE/"inputs/eligible.npy")
    noise=SOURCE/"inputs"/f"{c}.npy"
    sha=json.loads((SOURCE/"inputs/annotation_hashes.json").read_text())[c]
    oracle=grid.worker.AcquiredOracle(noise,eligible,sha)
    primary=SOURCE/"geometry/cache"
    rows=np.load(primary/"first.npy")
    state=grid.Continuation(primary)
    with np.load(SOURCE/"orders"/c/"uherding.npz") as ref:
        np.testing.assert_array_equal(rows,ref["local"][:100])
        reference_query=ref["local"][100:200].copy()
        reference_obs=ref["known"][:100].copy()
    known=oracle.query(eligible[rows])
    np.testing.assert_array_equal(known,reference_obs)
    cfg=grid.config()
    assert cfg.RNG_SEED==0 and cfg.MODEL.NUM_CLASSES==50 and cfg.OPTIM.MAX_EPOCH==300
    raw=np.asarray(grid.features("train")[eligible])
    unit=grid.worker.a.unit_features(raw)
    dest=ROOT/"orders"/c
    dest.mkdir(parents=True,exist_ok=True)
    diagnostics=[]
    for target in range(200,1401,100):
        shared=target==200
        checkpoint=(SOURCE/"orders"/c if shared else dest/arm)/f"cal_{len(rows):04d}"
        if shared:
            assert (checkpoint/"training_summary.json").is_file() and (checkpoint/"best.pt").is_file()
        captured=[]
        ev=grid.worker.evaluate
        native=ev.study.margin_weights
        def observe_probabilities(p):
            captured.append(p)
            return native(p)
        ev.study.margin_weights=observe_probabilities
        try:
            margin,aux=ev.calibrated_margin(raw,unit,rows,known,cfg,checkpoint)
        finally:
            ev.study.margin_weights=native
        assert len(captured)==1 and captured[0].shape==(len(eligible),50)
        if shared:
            baseline,_=grid.Continuation(primary).query(margin)
            np.testing.assert_array_equal(reference_query,baseline)
        omega=weights(unit,rows,known,captured[0],count_only=arm=="class_count")
        assert np.isfinite(omega).all() and omega.min() >= 0 and omega.max() > 0
        selected,_=state.query(omega)
        diagnostics.append(dict(pre_budget=len(rows),membership_key=grid.worker.study.membership_key(eligible[rows],known),
                                temperature=float(aux["temperature"]),checkpoint_sha256=grid.digest(checkpoint/"best.pt"),
                                mean_weight=float(omega.mean()),zero_targets=int((omega==0).sum())))
        rows=np.r_[rows,selected]
        known=np.r_[known,oracle.query(eligible[selected])]
        assert len(np.unique(rows))==target
        print(c,target,flush=True)
    np.testing.assert_array_equal(known,np.load(noise)[eligible[rows]])
    grid.worker.study.save_npz(dest/(arm+".npz"),local=rows,rows=eligible[rows],known=known)
    grid.worker.write(dest/(arm+"_audit.json"),dict(shared_100=True,u_query_200="exact",annotation_sha256=sha,batches=diagnostics))


def run(index):
    c, arm = C[index // 2], ARMS[index % 2]
    if not (ROOT/"orders"/c/(arm+".npz")).is_file():
        acquire(index)
    raw=Path(grid.__file__).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    check="assert len(rows) == 2000 or"
    assert raw.decode().count(check)==1
    scope=dict(grid.__dict__)
    exec(compile(raw.decode().replace(check,"assert len(rows) == 1400 or"),grid.__file__,"exec"),scope)
    scope.update(ROOT=ROOT,BUDGETS=B,task=lambda i:(C[i // 2], ARMS[i % 2]))
    scope["fit"](index)


if __name__ == "__main__":
    run(int(sys.argv[1]))
