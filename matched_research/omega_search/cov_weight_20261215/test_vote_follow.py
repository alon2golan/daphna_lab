"""Independent tiny examples and archive invariants for vote follow-ups."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from evidence import HERE, BANKS, margin_weight, centered, pilot, sha
from evidence_blend import Blended
from vote_space import VoteSpace
from vote_count import adjust
from vote_reliability import hits, keep, uncertain
from vote_overlap import Shared, overlap
from immediate import immediate


def toy():
    rng = np.random.default_rng(92300)
    x = pilot.unit(rng.standard_normal((24, 7)).astype('f'))
    f = centered(x)
    z = pilot.unit(rng.standard_normal((24, 4)))
    ids = np.array([2,7,4,11,13,1,14])
    labels = np.arange(len(x)) % 4
    parent = Blended(f, lambda i: labels[i])
    seen = []
    def ask(i):
        seen.extend(i.tolist())
        assert seen == ids[:len(seen)].tolist()
        return labels[i]
    candidate = VoteSpace(f, x, ask, None)
    for n in [3, 7]:
        subset = ids[:n]
        w = parent(z, subset, 'times')
        expected = w.copy()
        for j in range(len(x)):
            best = subset[np.argmax(x[subset]@x[j])]
            scores = np.bincount(labels[subset], weights=np.maximum(0, f[subset]@f[j])**2, minlength=4)
            if scores.argmax() != labels[best]:
                expected[j] = 1/(1+np.sum((z[subset]@z[j])**2))
        np.testing.assert_allclose(candidate(z, subset, 'conflict'), expected, atol=1e-6)
    assert seen == ids.tolist()
    for nearest in [True, False]:
        true = []
        for own in ids:
            other = ids[ids != own]
            if nearest:
                predicted = labels[other[np.argmax(x[other]@x[own])]]
            else:
                v = np.maximum(0, f[other]@f[own])**2
                predicted = np.bincount(labels[other], weights=v).argmax() if v.sum() else -1
            true.append(predicted == labels[own])
        have = hits(f, x, ids, labels[ids], 4, nearest)
        np.testing.assert_array_equal(have, true)
        assert keep(f, ids, have, False) == (1+sum(true))/9
        q = keep(f, ids, have, True)
        for j in range(len(x)):
            v = np.maximum(0, f[ids]@f[j])**2
            np.testing.assert_allclose(q[j], (1+v@have)/(2+v.sum()), atol=2e-7)
    np.testing.assert_allclose(uncertain(np.array([.5, 1.]), .75), [.25, 1])
    votes = np.array([[1., 0.], [.5, 0.], [0., 0.]])
    squares = np.array([[.25,0.], [.25,0.], [0.,0.]])
    base = margin_weight(votes,squares)
    np.testing.assert_allclose(uncertain(base, .5),base)
    for rule,den in [('classmean',[4.,1.,1.]),('shrinkmean',[4+5/3,1+5/3,5/3])]:
        u = adjust(votes, squares, np.array([4,1,0]), rule)
        h = 1/den[0]
        s = .5/den[1]
        v = 4*(.25/den[0])**2 + (.5/den[1])**2
        np.testing.assert_allclose(u, [v/(v+(h-s)**2),1.])
    np.testing.assert_allclose(adjust(votes,squares,[4,1,0],'winner'), [base[0]*10/17, 1])
    for name in ['onlyf','jointf','meanf']:
        w = Shared(f, None)
        for n in [3,7]:
            a = z[ids[:n]]@z.T
            b = f[ids[:n]]@f.T
            direct = {'onlyf':b*b, 'jointf':np.maximum(0,a)*np.maximum(0,b),'meanf':(a*a+b*b)/2}
            np.testing.assert_allclose(w(z,ids[:n],name), 1/(1+direct[name].sum(0)), atol=1e-6)
    k = rng.integers(0,1000,size=(24,24),dtype=np.int32)
    for features in [None,f]:
        a = immediate(csr_matrix(k),z,limit=19,features=features)
        selected = []
        cover = np.zeros(24,int)
        for i in a:
            m = np.sum((z[selected]@z.T)**2,axis=0)
            if features is not None:
                m = (m + np.sum((f[selected]@f.T).astype(float)**2, axis=0))/2
            scores = np.maximum(0,k-cover)@np.rint(100000/(1+m)).astype(np.int64)
            scores[selected] = -1
            assert i == scores.argmax()
            selected.append(i)
            cover = np.maximum(cover,k[i])


def archive():
    data = pd.read_csv(HERE/'vote_trials.csv')
    assert len(data)==3600 and data.seed.eq(0).all()
    human = data[data.condition.eq('cifar100n')]
    assert set(human.annotation_sha256)=={'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'}
    assert (human.groupby(['bank','method']).size()==20).all() and len(human)==480
    assert not data.duplicated(['bank','condition','budget','method']).any()
    assert data.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    pins = pd.read_csv(HERE/'vote_online_lock.csv').set_index('bank')
    online = pd.read_csv(HERE/'vote_online.csv')
    for b in BANKS:
        a = np.load(HERE/f'vote_online_{b}.npz')['ids']
        ref = np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        assert pins.loc[b].order_digest == sha(a) and len(a)==len(np.unique(a))==2000 and a[0]==ref[0]
        for n,g in online[online.bank.eq(b)].groupby('budget'):
            assert g.vs_parent.eq(len(np.setdiff1d(a[:n],ref[:n]))).all()
    r = pd.read_csv(HERE/'vote_expected.csv')
    g = r[r.condition.str.startswith('sym')].merge(r[r.condition.eq('clean')],on=['bank','budget','method'])
    chance = np.where(g.bank.eq('imagenet50'),50/49,100/99)
    # The simulator flips a rounded count on the full ImageNet50 training array.
    sizes = np.where(g.bank.eq('imagenet50'), 57847+6427, 50000)
    expected = chance*np.rint(sizes*g.condition_x.str[3:].astype(float)/100)/sizes
    np.testing.assert_allclose(g.expected_x,(1-expected)*g.expected_y+expected*(100/np.where(g.bank.eq('imagenet50'),50,100)),atol=1e-6)
    print('Verified all four weight families, immediate greedy scoring, matching draws and exact symmetric expectations.')


if __name__ == '__main__':
    toy()
    archive()
