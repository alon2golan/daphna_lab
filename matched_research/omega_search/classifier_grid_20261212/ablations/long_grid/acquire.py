"""Continue only the saved acquisition prefixes. U-Herding keeps its original calibration."""
import sys,tempfile
from common import *
from scipy.sparse import load_npz,csr_matrix
from split_selector import Continuation

def pc(b,rows,n):
    if b=='byol':
        e=np.load(P/'cifar100_probcover_all_20261202/edges.npz')['edges']
        g=csr_matrix((np.ones(e.shape[1],dtype=np.int32),(e[0],e[1])),shape=(n,n))
    else:
        folder='cov085_20261215' if b=='imagenet50' else 'cifar100_covsplit_20261208/simclr'
        g=load_npz(P/folder/'geometry/radius.npz').tocsr()
    assert g.shape==(n,n) and np.all(g.diagonal()==1)
    # Same as the released graph_df.x bincount. Remove edges incident on
    # newly covered targets only. Tied unused rows are in original ID order.
    reverse=g.tocsc()
    degrees=np.diff(g.indptr).astype('int64')
    seen=np.zeros(n,bool)
    out=[]
    for t in range(10000):
        i=degrees.argmax()
        if degrees[i]<=0:
            assert seen.all() and b=='imagenet50' and t==9047
            # Every still-unlabeled ID has zero marginal gain. Preserve the
            # original lowest-row tie rule among valid remaining candidates.
            print('All targets covered',b,t,flush=True)
            out.extend(np.setdiff1d(np.arange(n),out)[:10000-t])
            break
        if t<len(rows):assert i==rows[t],(b,t,i,rows[t])
        out.append(i)
        ids=g.indices[g.indptr[i]:g.indptr[i+1]]
        ids=ids[~seen[ids]]
        seen[ids]=True
        for j in ids:degrees[reverse.indices[reverse.indptr[j]:reverse.indptr[j+1]]]-=1
    return np.array(out)

def run(task):
    u=task>=3
    b,c=TASKS[task-3] if u else (BANKS[task],'clean')
    m,elig=checked(b)
    cache=(P/'cifar100_broadcast_margin_20261129/sparse/cache' if b=='byol'
        else Path(m['source'])/'geometry/cache')
    state=Continuation(cache)
    old=archived(b,m)
    if not u:
        fixed=pc(b,old[11],len(elig))
        save(history(b,'probcover'),ids=fixed)
        rows=old[10]
        name='maxherding'
    else:
        import grid
        from native import worker
        name='uherding_'+c
        rows=np.load(ROOT/f'{b}_initial.npz')[c]
        ann=arr(*m['annotations'][c])[elig]
        raw=arr(m['train'],m['raw_hash'])[elig]
        unit=worker.a.unit_features(raw)
        if b=='imagenet50':cfg=grid.config()
        else:
            cfg=worker.a.configuration(epochs=300)
            cfg.merge_from_file(str(Path(m['source'])/'inputs/config.yaml'))
        assert cfg.MODEL.NUM_CLASSES==(50 if b=='imagenet50' else 100) and cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    path=history(b,name)
    if path.exists():
        oldids=get(b,name)
        np.testing.assert_array_equal(oldids[:2000],rows)
        rows=oldids
    np.testing.assert_array_equal(rows[:100],np.load(cache/'first.npy'))
    for i in rows[100:]:state.add(i)
    while len(rows)<10000:
        if u:
            with tempfile.TemporaryDirectory() as folder:
                w,_=worker.evaluate.calibrated_margin(raw,unit,rows,ann[rows],cfg,Path(folder)/'fit')
        else:w=np.ones(len(elig))
        new,_=state.query(w)
        rows=np.r_[rows,new]
        assert len(rows)==len(np.unique(rows))
        if len(rows)%500==0 or u:
            save(path,ids=rows)
            print(b,name,len(rows),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
