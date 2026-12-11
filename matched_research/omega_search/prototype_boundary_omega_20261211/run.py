import sys
from pathlib import Path
import numpy as np
import grid
from native import worker
from split_selector import Continuation
from snapshot_io import use_copied_inputs
from boundary import target_weights, boundary_distances

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
MAX=P/"prototype_maxherding_20261211"
sys.path.insert(0,str(MAX))
from maxhead import PROTO,t,read_order,membership,write_csv

METHOD="prototype_boundary"
CASES=["clean","sym20","sym30","sym40","sym50","cifar100n"]
TASKS=[(bank,c) for c in CASES for bank in ("byol","simclr","imagenet50") if (bank,c)!=("imagenet50","cifar100n")]
CHECK=(200,400,800,1400)


def run(index):
    bank,c=TASKS[index]
    _,src,view,eligible,ann,_,truth=t.archive(bank)
    cache=P/"cifar100_broadcast_margin_20261129/sparse/cache" if bank=="byol" else src/"geometry/cache"
    maps=MAX/bank/"geometry" if bank=="imagenet50" else PROTO/"confirmation"/bank/"geometry"
    cert=t.read(maps/"manifest.json")["files"]
    files=[maps/f"local_{s}.npy" for s in ("train","test")]
    for file in files: assert t.sha(file)==cert[file.name]
    features,test=[np.load(file,mmap_mode="r") for file in files]
    oracle=worker.AcquiredOracle(ann[c][0],eligible,ann[c][1])
    known_rows=np.load(cache/"first.npy")
    known=oracle.query(eligible[known_rows])
    max_order=read_order(bank,src,"clean","maxherding",eligible)
    np.testing.assert_array_equal(known_rows,max_order[:100])
    unit_batch,_=Continuation(cache).query(np.ones(len(eligible)))
    np.testing.assert_array_equal(unit_batch,max_order[100:200])
    np.testing.assert_allclose(boundary_distances(np.array([[1.,0.],[.6,.8]]),np.eye(2)),
                               np.array([1.,.2])/np.sqrt(2))
    work=ROOT/bank
    folder=work/"orders"/c
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(METHOD+".npz")
    if not path.is_file():
        state=Continuation(cache)
        for b in range(200,1401,100):
            omega=target_weights(features,known_rows,known)
            assert omega.min()>0 and omega.max()<1 and abs(omega.mean()-.5)<1e-7
            picked,_=state.query(omega)
            known_rows=np.r_[known_rows,picked]
            known=np.r_[known,oracle.query(eligible[picked])]
            assert len(np.unique(known_rows))==b
        worker.study.save_npz(path,local=known_rows,rows=eligible[known_rows],known=known)
    else:
        with np.load(path) as order:
            known_rows=order["local"];known=order["known"]
            np.testing.assert_array_equal(eligible[known_rows],order["rows"])
    np.testing.assert_array_equal(known,np.load(ann[c][0])[eligible[known_rows]])
    predictor=t.original(False)["predict"]
    results=[]
    for b in range(100,1401,100):
        ids=known_rows[:b]; y=known[:b]
        pred=predictor(features,test,ids,y)
        results.append(dict(bank=bank,condition=c,budget=b,seed=0,annotation_sha256=ann[c][1],
                            membership_key=membership(eligible[ids],y),local=100*np.mean(pred==truth)))
    metrics=work/"scores";metrics.mkdir(exist_ok=True)
    write_csv(metrics/(c+"_local.csv"),results)
    if bank=="imagenet50":
        code=Path(grid.__file__)
        assert t.sha(code)=="9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"
        src_text=code.read_text();before="assert len(rows) == 2000 or";assert src_text.count(before)==1
        ns=dict(grid.__dict__);exec(compile(src_text.replace(before,"assert len(rows) == 1400 or"),str(code),"exec"),ns)
        ns.update(ROOT=work,BUDGETS=CHECK,task=lambda i:(c,METHOD));ns["fit"](0)
    else:
        use_copied_inputs(worker.evaluate.inputs)
        plan=worker.checked_plan(src);arrays,e,cfg=worker.load_data(src,plan);np.testing.assert_array_equal(e,eligible)
        assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
        inputs=work/"inputs"
        try:inputs.symlink_to((src/"inputs").resolve(),target_is_directory=True)
        except FileExistsError:pass
        assert inputs.resolve()==(src/"inputs").resolve()
        desc=plan["noises"][c];assert desc["observed_sha256"]==ann[c][1]
        task=dict(id=c+"_"+METHOD,method=METHOD,condition=c,noise_type=desc["type"],noise_rate=desc["requested_rate"])
        rows=eligible[known_rows];rec=[]
        for b in CHECK:
            chosen=rows[:b];y=known[:b]
            folder=work/"trajectories"/task["id"]/f"budget_{b:04d}"
            score=worker.evaluate.checkpoint(work,folder,plan,task,arrays,chosen,y,e[~np.isin(e,chosen)],{})
            assert score["membership_key"]==membership(chosen,y) and score["full_test_count"]==len(truth)
            rec.append(dict(method=METHOD,condition=c,budget=b,seed=0,annotation_sha256=ann[c][1],membership_key=membership(chosen,y),
                            mlp=score["classifier_accuracy_percent"],one_nn=score["accuracy_1nn_percent"]))
        write_csv(work/"trajectories"/task["id"]/"accuracy.csv",rec)


if __name__=="__main__":
    run(int(sys.argv[1]))
