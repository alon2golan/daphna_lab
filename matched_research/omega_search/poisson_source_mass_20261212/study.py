"""Use the actual frozen feature banks and archived labeled orders."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
import torch
import torch.nn.functional as F
from model import PIN, authors, geometry, operators, mixing_times, cell_masses, source

ROOT=Path(__file__).resolve().parent
BUDGETS=tuple(range(100,1401,100))
FOUR=(100,400,800,1400)
CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')


def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def membership(ids,y):
    h=hashlib.sha256()
    for v in (ids,y):
        a=np.ascontiguousarray(v,dtype=np.int64);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def frozen(bank,arm):
    if bank in ('stl21','stl22'):
        draw=int(bank[-2:]);inputs=Path('/private/tmp/flip-agreement-20261212/shared/stl');pins=json.loads((inputs/'manifest.json').read_text())
        for file,pin in pins['inputs'].items():assert sha(inputs/file)==pin
        def read(stem):return np.load(inputs/(stem+'.npy'))
        observed={}
        for tag,pin in pins['annotations'].items():
            case,number=tag.split('_');number=int(number)
            if number!=draw and not(draw==21 and case=='clean'):continue
            assert sha(inputs/(tag+'.npy'))==pin;observed[case]=(number,pin,read(tag))
        hist=inputs/'base_orders/maxherding.npy';assert sha(hist)==pins['orders'][hist.name]
        rows=read('eligible');np.testing.assert_array_equal(rows,np.arange(5000));truth=read('truth');np.testing.assert_array_equal(np.bincount(truth),np.full(10,800))
        return read('canonical'),read('test'),truth,rows,np.load(hist),observed
    if bank=='fresh':
        parent=ROOT.parent/'prototype_asymmetric_20261211/fresh_simclr';sys.path.insert(0,str(parent));import measure
        raw,test,truth,rows,ids,labels=measure.inputs()
        if arm=='probcover':
            order=measure.DATA/'orders/probcover.npy';manifest=json.loads((measure.PORTABLE/'geometry.json').read_text());assert sha(order)==manifest['orders']['probcover'];ids=np.load(order)
        return raw,test,truth,rows,ids,labels
    assert arm=='maxherding'
    sys.path.insert(0,str(ROOT.parent/'prototype_maxherding_20261211'));from maxhead import native_archive,t
    t.CASES=CASES
    raw,test,sets,rows,ids,y,hashes=native_archive(bank);truth=sets['official_test'][1]
    assert len(test)==len(truth) and (bank=='imagenet50')==('cifar100n' not in y)
    return raw,test,truth,rows,ids,{case:(0,hashes[case],val) for case,val in y.items()}


def save_csv(path,rows):
    tmp=path.with_suffix('.pending')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n');writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def setup(bank,raw,test,device):
    cache=Path(os.environ.get('POISSON_CACHE','/private/tmp/poisson-source-mass-20261212' if bank in ('fresh','stl21','stl22') else str(ROOT/'cache')))/bank
    cache.mkdir(parents=True,exist_ok=True);out=ROOT/bank;out.mkdir(exist_ok=True)
    cw,ce=cache/'graph.npz',cache/'extension.npz';manifest=out/'graph.json'
    if manifest.is_file() and cw.is_file() and ce.is_file():
        pins=json.loads(manifest.read_text());assert sha(cw)==pins['graph_sha256'] and sha(ce)==pins['extension_sha256'];w=sparse.load_npz(cw);ext=sparse.load_npz(ce)
        z=F.normalize(torch.tensor(np.asarray(raw),dtype=torch.float32,device=device),dim=1)
    else:
        w,ext,z=geometry(raw,test,device)
        sparse.save_npz(cw,w,compressed=False);sparse.save_npz(ce,ext,compressed=False)
        components=csgraph.connected_components(w,directed=False)[1]
        manifest.write_text(json.dumps(dict(bank=bank,train=len(raw),test=len(test),directed_neighbors_after_self=9,components=len(np.unique(components)),component_sizes=np.bincount(components).tolist(),
             graph_entries=w.nnz,authors_sha256=PIN,graph_sha256=sha(cw),extension_sha256=sha(ce)),indent=2)+'\n')
    assert w.shape==(len(raw),len(raw)) and ext.shape==(len(test),len(raw))
    return w,ext,z,cache


def green_columns(transition,q,ext,order,times,cache,arm,device):
    dest=cache/arm;dest.mkdir(exist_ok=True)
    widths=100
    def csr(a):
        return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype('int32')),torch.from_numpy(a.indices.astype('int32')),torch.from_numpy(a.data.astype('float32')),size=a.shape).to(device)
    if device=='cuda':matrix,extension=csr(transition),csr(ext)
    else:matrix,extension=transition.astype('float32'),ext.astype('float32')
    for start in range(0,len(order),widths):
        stop=min(len(order),start+widths);take=order[start:stop]
        required=sorted({t for (b,case),t in times.items() if b>start})
        files={t:dest/f'block{start:04d}_T{t}.npy' for t in required}
        missing=[t for t in required if not files[t].exists()]
        if missing:
            db=np.zeros((len(q),len(take)),np.float32);db[take,np.arange(len(take))]=q[take]
            if device=='cuda':db=torch.from_numpy(db).to(device);u=torch.zeros_like(db)
            else:u=np.zeros_like(db)
            for t in range(1,max(missing)+1):
                u=db+matrix@u
                if t in missing:
                    out=extension@u;values=out.cpu().numpy() if device=='cuda' else out
                    temporary=files[t].with_suffix('.pending.npy');np.save(temporary,values);temporary.replace(files[t])
        yield stop


def run(bank,arm,prep=False):
    device='cpu' if bank in ('fresh','stl21','stl22') else 'cuda'
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    raw,test,truth,rows,order,labels=frozen(bank,arm)
    assert len(order)==len(set(order))==1400 and len(test)==len(truth)
    w,ext,z,cache=setup(bank,raw,test,device)
    if prep:return
    degree,q,transition,walk=operators(w)
    out=ROOT/bank/arm;out.mkdir(exist_ok=True);dest=out/'accuracy.csv'
    massfile=out/'mixing.json';components=csgraph.connected_components(w,directed=False)[1]
    if massfile.exists():
        recorded=json.loads(massfile.read_text());times={(v['budget'],v['condition']):v['steps'] for v in recorded['finished']};rejected=recorded['unavailable']
    else:
        times,rejected=mixing_times(walk,degree,components,order,BUDGETS,labels,device)
        massfile.write_text(json.dumps(dict(release_start='1-unweighted_observed_frequency_at_selected_class',component_sizes=np.bincount(components).tolist(),finished=[dict(budget=b,condition=c,steps=t) for (b,c),t in sorted(times.items())],unavailable=rejected),indent=2)+'\n')
    masses=cell_masses(z,order,BUDGETS)
    audits=[dict(budget=b,weight_min=float(masses[b].min()),weight_max=float(masses[b].max()),effective_labels=float(b*b/(masses[b]**2).sum())) for b in BUDGETS]
    save_csv(out/'mass_audit.csv',audits);print(bank,arm,'valid mixing',len(times),'unavailable',len(rejected),'range',(min(times.values()),max(times.values())) if times else None,flush=True)
    if not times:return
    first=min(times,key=lambda v:(v[0],v[1]!='clean',v[1]));print('direct official replay',first,flush=True)
    results=list(csv.DictReader(dest.open())) if dest.is_file() else []
    if results and 'release_protocol' not in results[0]:
        legacy=out/'unpublished_uniform_start.csv';assert not legacy.exists();dest.rename(legacy)
        audit=out/'author_replay.json'
        if audit.exists():audit.rename(out/'unpublished_uniform_replay.json')
        results=[]
    assert all(r['release_protocol']=='historical_centered_start' for r in results)
    done={(int(r['budget']),r['condition']) for r in results}
    for b in green_columns(transition,q,ext,order,times,cache,arm,device):
        if all((b,c) in done for c in labels):continue
        ids=order[:b]
        for case in sorted(labels,key=lambda c:(c!=first[1],c)):
            if (b,case) in done or (b,case) not in times:continue
            draw,pin,y=labels[case];t=times[b,case]
            g=np.concatenate([np.load(cache/arm/f'block{j:04d}_T{t}.npy') for j in range(0,b,100)],axis=1)
            assert g.shape==(len(test),b)
            obs=y[ids];row=dict(bank=bank,selector=arm,condition=case,draw=draw,seed=0,budget=b,annotation_sha256=pin,membership_key=membership(rows[ids],obs),test_count=len(truth),release_protocol='historical_centered_start')
            for name,weights in [('unit',np.ones(b)),('mass',masses[b]),('half',(1+masses[b])/2)]:
                cls,rhs,scale=source(obs,weights);f=(g@rhs)*scale;pred=cls[f.argmax(1)]
                row[name]=100*np.mean(pred==truth)
                if name=='unit' and (b,case)==first:
                    sol,time=authors()['poisson'](w,ids,obs.copy());assert time==t
                    ref=ext@sol.T;h=cls[ref.argmax(1)];difference=int(np.sum(h!=pred));assert difference<=1, difference
                    relative=float(np.max(np.abs(ref-f))/max(np.max(np.abs(ref)),1e-30));assert relative<1e-4
                    gauge=float(np.max(np.abs((degree+1e-10)@sol.T))/degree.sum());assert gauge<1e-7
                    (out/'author_replay.json').write_text(json.dumps(dict(budget=b,condition=case,mixing_steps=t,relative_max_score_error=relative,distinct_predictions=difference,test_images=len(truth),degree_gauge_residual=gauge,authors_source=PIN),indent=2)+'\n')
                if b in FOUR:np.save(out/f'{case}_{b}_{name}.npy',pred.astype('int16'))
            results.append(row);done.add((b,case))
        if results:save_csv(dest,results)
        print(bank,arm,'budget',b,'rows',len(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('selector',choices=['maxherding','probcover']);p.add_argument('--prepare',action='store_true');a=p.parse_args();run(a.bank,a.selector,a.prepare)
