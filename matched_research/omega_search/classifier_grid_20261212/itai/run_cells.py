"""Default protected propagation followed by Itai's full validation-selected student."""
import csv, fcntl, tempfile, time, math, json, sys, os
from pathlib import Path
import numpy as np
import torch
import scipy.sparse as sp
from inputs import HERE,features,a,propagation,membership,training,write_json
from common import P,ROOT,arr,digest,read,key,history,get,TASKS
from cells import BANKS,AL,CASES,BUDGETS,valid,name,schedule,warm

def output(cell):
    return HERE/'results'/cell[0]/(name(cell)+'.json')

def npc_key(bank,case,n):
    return history(bank,f'npc_{case}_{n}')

def roster():
    with (HERE/'roster.csv').open() as f:
        return {(r['bank'],r['condition'],r['method'],int(r['budget'])):r for r in csv.DictReader(f)}

class Study:
    def __init__(self,bank):
        self.bank=bank
        self.cfg,self.m,self.x,self.el,self.val=features(bank)
        self.H=self.cfg.MODEL.NUM_CLASSES
        graph=read(HERE/'graphs'/(bank+'.json'))
        assert graph['bank']==bank and graph['raw']==self.m['raw_hash'] and graph['config']==self.cfg.dump()
        self.gid=graph['graph']['kernel_sha256']
        path=graph['graph']['path']
        assert digest(path)==self.gid
        self.k=sp.load_npz(path)
        self.test=arr(Path(self.m['view'])/'test_features.npy',self.m['test_features_sha256'])
        self.truth=arr(Path(self.m['view'])/'test_targets.npy',self.m['test_targets_sha256'])
        self.clean=arr(*self.m['annotations']['clean'])
        self.targets={c:arr(*v) for c,v in self.m['annotations'].items()}
        self.lookup=roster()
        self.first=dict(np.load(ROOT/(bank+'_initial.npz'),allow_pickle=False))
        self.npcdir=P/'classifier_grid_20261212/npc'/bank
        self.npcpin=read(self.npcdir/'manifest.json')['retained_sha256']
        self.hold={}
        self.raw_test=a.unit_features(self.test)
        assert len(self.test)==len(self.truth)==self.m['test_count']
        print('Loaded',bank,self.x.shape,self.test.shape,self.gid,flush=True)

    def selection(self,cell):
        b,c,m,n=cell
        assert valid(*cell) and self.bank==b
        if m=='npc':
            if n<=2000:
                if c not in self.hold:
                    self.hold[c]=dict(arr(self.npcdir/'retained'/(c+'.npz'),self.npcpin[c]))
                ids=self.hold[c]['local_'+str(n)]
            else:
                path=npc_key(b,c,n)
                if not path.is_file():return
                with np.load(path,allow_pickle=False) as data:
                    assert len(data['acquired'])==n
                    ids=data['ids']
                    np.testing.assert_array_equal(data['acquired'][data['mask']],ids)
        elif m=='random':
            ids=np.random.default_rng(0).permutation(len(self.el))[:n]
        elif m=='uherding':
            if n<=2000:ids=self.first[c][:n]
            else:
                path=history(b,'uherding_'+c)
                if not path.is_file():return
                ids=get(b,'uherding_'+c)[:n]
                if len(ids)<n:return
                np.testing.assert_array_equal(ids[:2000],self.first[c])
        else:ids=get(b,m)[:n]
        assert 0<len(ids)<=n and (len(ids)==n or m=='npc')
        assert len(set(ids))==len(ids) and ids.min()>=0 and ids.max()<len(self.el)
        rows=self.el[ids]
        labels=self.targets[c][rows]
        identity=key(rows,labels)
        matched=self.lookup.get(cell)
        if n<=2000 and (m,c)!=('random','cifar100n'):assert matched
        if matched:
            assert matched['membership_key']==identity and int(matched['fitted_count'])==len(ids)
            assert matched['annotation_sha256']==self.m['annotations'][c][1]
            assert int(matched['test_count'])==len(self.truth)
        return rows,labels,identity

    def run(self,cell,selected):
        b,c,m,n=cell
        rows,y,identity=selected
        u=self.el[~np.isin(self.el,rows)]
        assert not np.intersect1d(self.val,np.r_[rows,u]).size
        started=time.monotonic()
        v0=a.seed_evidence(self.k,rows,y,self.H)
        v,info,_=propagation.run(self.k,v0,rows,y,rounds=50,early_stop=True,mutable_labeled=False)
        np.testing.assert_array_equal(v[rows],v0[rows])
        q,admitted,w,_=a.prepare_targets(v,rows,u,self.cfg)
        group=membership.make(q,w,admitted,rows,y,u,method='labeled_and_unlabeled',mutable_labeled=False)
        np.testing.assert_array_equal(group['indices'][:len(rows)],rows)
        np.testing.assert_array_equal(group['labels'][rows],y)
        assert group['hard'][rows].all() and group['hard'].sum()==len(y)
        assert (group['soft']==admitted).all() and not admitted[self.val].any()
        base=dict(bank=b,condition=c,method=m,budget=n,seed=0,draw=0,membership_key=identity,
                  annotation_sha256=self.m['annotations'][c][1],fitted_count=len(rows),test_count=len(self.truth),
                  graph_sha256=self.gid,rounds=int(info['rounds']),stop=info['termination'],
                  admitted=int(admitted.sum()),train_count=len(group['indices']),validation_count=len(self.val))
        print('Propagated',name(cell),'steps',base['rounds'],'soft',base['admitted'],'seconds',round(time.monotonic()-started,2))
        del v0,v
        def observe(log):
            if log['epoch'] in [1,10,50,100,200,300]:
                print(name(cell),'epoch',log['epoch'],'elapsed',round(time.monotonic()-started,2))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'student'
            model,report=training.fit(self.x,self.H,group,q,w,self.val,self.clean[self.val],
                                      self.test,self.cfg,out,device='cpu',observer=observe)
            assert report['epochs']==300 and not report['training_has_unrevealed_or_test_labels']
            assert report['validation_count']==len(self.val)
            assert report['optimizer_steps']==300*math.ceil(base['train_count']/100)
            pred=a.predict(model,self.raw_test,'cpu',batch_size=100)
            assert pred.shape==self.truth.shape
            correct=int(np.count_nonzero(pred==self.truth))
            pin=digest(out/'best.pt')
        record=dict(**base,epochs=300,epoch=int(report['best_epoch']),steps=int(report['optimizer_steps']),
                    correct=correct,itai=100*correct/len(pred),model_sha=pin,device='cpu')
        write_json(output(cell),record)
        print('Complete',name(cell),record['itai'],round(time.monotonic()-started,2))

    def attempt(self,cell):
        if output(cell).exists():return False
        lock=HERE/'locks'/(name(cell)+'.lock')
        lock.parent.mkdir(exist_ok=True)
        with lock.open('a') as gate:
            try:fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return False
            if output(cell).exists():return False
            selected=self.selection(cell)
            if selected is None:return False
            self.run(cell,selected)
            return True

if __name__=='__main__':
    i=int(sys.argv[1])
    cmd=sys.argv[2]
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    if cmd=='warm':
        cell=warm()[i]
        Study(cell[0]).attempt(cell)
    elif cmd=='verify':
        b=BANKS[i]
        s=Study(b)
        ok=[cell for cell in schedule(b) if s.selection(cell) is not None]
        print('Verified',b,len(ok),'ready from',len(list(schedule(b))))
    else:
        raise ValueError(cmd)
