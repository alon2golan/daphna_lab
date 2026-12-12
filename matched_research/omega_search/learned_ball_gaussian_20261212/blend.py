"""Pair-agreement calibration of a single Gaussian/ball kernel mixture."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "prototype_jackknife_20261212"
sys.path.insert(0, str(OLD))
from orders import CASES, DATA, FULL, checked_inputs, gaussian_batch, publish, sha
sys.path.insert(0, str(FULL))
from geometry import raw_geometry

METHODS = ("learned_blend", "half_blend")
MAX_BUDGET = 1400
BATCH = 100


def fit(kernel, ball, agreement):
    """All-pair least squares with free intercept and two nonnegative slopes."""
    design = np.column_stack((kernel, ball)).astype(float)
    means = design.mean(axis=0)
    design -= means
    response = np.asarray(agreement, dtype=float)
    mean_y = response.mean()
    gram = design.T @ design
    rhs = design.T @ (response - mean_y)
    options = []
    for i in range(2):
        theta = np.zeros(2)
        if gram[i, i] > 0:
            theta[i] = max(0., rhs[i] / gram[i, i])
        options.append(theta)
    if np.linalg.matrix_rank(gram) == 2:
        interior = np.linalg.solve(gram, rhs)
        if (interior >= 0).all():
            options.append(interior)
    improvement = np.array([2 * t @ rhs - t @ gram @ t for t in options])
    tol = 128 * np.finfo(float).eps * max(1., abs(improvement).max())
    best = next(t for t, s in zip(options, improvement) if s >= improvement.max()-tol)
    b, c = best
    intercept = float(mean_y - best @ means)
    if b+c > 0:
        ratio = float(c/(b+c))
    else:
        ratio = 0.
    return dict(intercept=intercept, gaussian=float(b), ball=float(c), ball_ratio=ratio,
                gram_rank=int(np.linalg.matrix_rank(gram)), fallback=bool(b+c == 0))


def fit_selected(kernel, balls, selected, observed_selected):
    first, second = np.triu_indices(len(selected), 1)
    ks = kernel[np.ix_(selected, selected)][first, second]
    os = balls[selected][:,selected].toarray()[first, second]
    ys = observed_selected[first] == observed_selected[second]
    return dict(history=len(selected), pair_count=len(ys), agreements=int(ys.sum()),
                inside=int(os.sum()), agreements_inside=int(np.sum(os & ys)), **fit(ks, os, ys))


def certify_math():
    rng = np.random.default_rng(2981)
    k = rng.uniform(size=120)
    o = k > .63
    for response in (.2+.3*k, .1+.5*o, .1+.4*k+.23*o, rng.uniform(size=len(k)),
                     np.ones(len(k)), -.3*k + .05*o):
        summary = fit(k, o, response)
        obs = np.array([summary["gaussian"], summary["ball"]])
        design = np.column_stack((k, o))
        n, _ = nnls(design-design.mean(0), response-np.mean(response))
        np.testing.assert_allclose(obs, n, atol=1e-11, rtol=1e-10)
    for sparse_o in (np.zeros(len(k), bool), np.ones(len(k), bool)):
        res = fit(k, sparse_o, .3*k)
        np.testing.assert_allclose((res["gaussian"], res["ball_ratio"]), (.3,0), atol=1e-11)
    assert fit(k,o,np.ones(len(k)))["fallback"]
    x = rng.normal(size=(17,5))
    x /= np.linalg.norm(x, axis=1)[:,None]
    k = np.exp(-np.sum((x[:,None]-x[None,:])**2,axis=2))
    o = k > np.exp(-1.2**2)
    for g, h in ((1.,0.),(0.,1.),(.3,.7),(.69,.31)):
        mixed = g*k+h*o
        for initial in ([], [1,4,10]):
            chosen = list(initial)
            start = mixed[chosen].max(0) if chosen else np.zeros(len(k))
            direct = []
            for _ in range(8):
                raw = k[chosen].max(0) if chosen else np.zeros(len(k))
                covered = o[chosen].any(0) if chosen else np.zeros(len(k),bool)
                gains = g*np.maximum(k-raw,0).sum(1)+h*(o & ~covered).sum(1)
                mixed_gain = np.maximum(mixed-(g*raw+h*covered),0).sum(1)
                np.testing.assert_allclose(gains, mixed_gain, atol=1e-12)
                gains[chosen] = -np.inf
                direct.append(int(gains.argmax()))
                chosen.append(direct[-1])
            lazy = gaussian_batch(sparse.csr_matrix(mixed),start.copy(),list(initial),np.ones(len(k)),8)
            np.testing.assert_array_equal(lazy,direct)
    for noise in (.2,.5):
        num = 7
        mat = np.full((num,num), noise/(num-1))
        np.fill_diagonal(mat, 1-noise)
        lam = 1-noise-noise/(num-1)
        np.testing.assert_allclose(mat@mat.T, (1-lam**2)/num+lam**2*np.eye(num), atol=1e-14)


class Bank:
    def __init__(self):
        self.kernel, self.balls, self.near, self.corrected = raw_geometry()
        self.balls.sort_indices()
        self.edges = sparse.load_npz(DATA / "unit_positive_edges.npz").tocsr()
        self.edges.sort_indices()
        self.n = self.kernel.shape[0]
        self.unit = np.ones(self.n)
        self.max_order = np.load(DATA / "orders/maxherding.npy")
        self.pc_order = np.load(DATA / "orders/probcover.npy")
        self.warm = self.max_order[:BATCH]
        self.fixed = None
        self.max_covered = self.kernel[self.warm].max(0)
        self.ball_covered = self.balls[self.warm].getnnz(axis=0)>0
        if self.corrected:
            raise ValueError("Radius threshold differs from monotone kernel on this bank")
        self.flags = self.edges.data > np.float32(np.exp(-.65**2))
        subset = sparse.csr_matrix((self.flags.copy(),self.edges.indices,self.edges.indptr), shape=self.edges.shape,copy=True)
        subset.eliminate_zeros()
        still_open = ~self.ball_covered
        assert (subset[:,still_open] != self.balls[:,still_open]).nnz == 0
        manifest = json.loads((FULL/"geometry.json").read_text())
        assert self.balls.nnz == manifest["radius_edges"]
        for name in ("maxherding","probcover"):
            assert sha(DATA/"orders"/f"{name}.npy")==manifest["orders"][name]

    def mixed(self, ratio):
        if ratio == 0:
            return self.edges
        if ratio == 1:
            return self.balls
        if ratio == .5 and self.fixed is not None:
            return self.fixed
        data = (1-ratio)*self.edges.data.astype(float) + ratio*self.flags
        out = sparse.csr_matrix((data,self.edges.indices,self.edges.indptr),shape=self.edges.shape,copy=False)
        if ratio == .5:
            self.fixed = out
        return out

    def certify_parents(self):
        selected = []
        ball_covered = np.zeros(self.n)
        for i in range(0,MAX_BUDGET,BATCH):
            picks = gaussian_batch(self.balls,ball_covered,selected,self.unit,BATCH)
            np.testing.assert_array_equal(picks,self.pc_order[i:i+BATCH])
            selected.extend(picks)
        raw_covered = np.zeros(self.n)
        first = gaussian_batch(self.kernel,raw_covered,[],self.unit,BATCH)
        np.testing.assert_array_equal(first,self.warm)
        np.testing.assert_array_equal(raw_covered,self.max_covered)
        for i in range(BATCH,MAX_BUDGET,BATCH):
            picks = gaussian_batch(self.edges,raw_covered,self.max_order[:i],self.unit,BATCH)
            np.testing.assert_array_equal(picks,self.max_order[i:i+BATCH])
        info = dict(maxherding_replay=MAX_BUDGET,probcover_replay=MAX_BUDGET,
                    near_radius_checked=self.near,corrected=self.corrected,
                    original_ball_edges=self.balls.nnz,gaussian_edges_retained=self.edges.nnz,
                    uncovered_ball_edges_missing=0,nnls_and_mixed_dense_tests=True,independent_sym_noise_identity=True)
        (ROOT/"replay.json").write_text(json.dumps(info,indent=2)+"\n")
        print("Regression, greedy formula and both paper-parent replays verified",flush=True)


def advance(bank, selected, raw_covered, ball_covered, ratio):
    covered = (1-ratio)*raw_covered.astype(float)+ratio*ball_covered
    picked = np.array(gaussian_batch(bank.mixed(ratio),covered,selected,bank.unit,BATCH))
    for start in range(0,BATCH,25):
        np.maximum(raw_covered, bank.kernel[picked[start:start+25]].max(0),out=raw_covered)
    ball_covered |= bank.balls[picked].getnnz(axis=0)>0
    return picked


def acquire(bank, ids, cases):
    orders_dir = ROOT/"orders"
    trace_dir = ROOT/"traces"
    orders_dir.mkdir(exist_ok=True)
    trace_dir.mkdir(exist_ok=True)
    half_order = None
    # Lookup is exact. Reuse a geometry-only batch when both its history and ratio match.
    cache = {}
    for case in CASES:
        draw, digest, observed = cases[case]
        for method in METHODS:
            path = orders_dir/f"{case}_{method}.npz"
            if method=="half_blend" and half_order is not None:
                publish(path,half_order,ids,observed)
                continue
            selected = bank.warm.copy()
            raw_covered = bank.max_covered.copy()
            ball_covered = bank.ball_covered.copy()
            trace = []
            publish(path,selected,ids,observed)
            while len(selected)<MAX_BUDGET:
                if method=="learned_blend":
                    rec = fit_selected(bank.kernel,bank.balls,selected,observed[selected])
                    ratio = rec["ball_ratio"]
                    trace.append(dict(condition=case,draw=draw,annotation_sha256=digest,**rec))
                else:
                    ratio = .5
                key = (selected.astype("<i8",copy=False).tobytes(),ratio)
                if key in cache:
                    picked, raw_covered, ball_covered = (v.copy() for v in cache[key])
                elif ratio==0 and np.array_equal(selected,bank.max_order[:len(selected)]):
                    picked = bank.max_order[len(selected):len(selected)+BATCH]
                    for start in range(0,BATCH,25):
                        np.maximum(raw_covered,bank.kernel[picked[start:start+25]].max(0),out=raw_covered)
                    ball_covered |= bank.balls[picked].getnnz(axis=0)>0
                    cache[key]=(picked.copy(),raw_covered.copy(),ball_covered.copy())
                else:
                    picked=advance(bank,selected,raw_covered,ball_covered,ratio)
                    cache[key]=(picked.copy(),raw_covered.copy(),ball_covered.copy())
                selected=np.r_[selected,picked]
                assert len(np.unique(selected))==len(selected)
                publish(path,selected,ids,observed)
            if method=="half_blend":
                half_order=selected
            else:
                (trace_dir/f"{case}.json").write_text(json.dumps(trace,indent=2)+"\n")
                print(case,"inside/all at 1300",trace[-1]["inside"],trace[-1]["pair_count"],
                      "positive ball fits",sum(r["ball_ratio"]>0 for r in trace),flush=True)
            print(case,method,len(selected),flush=True)


if __name__ == "__main__":
    certify_math()
    rows, labels = checked_inputs()
    bank = Bank()
    bank.certify_parents()
    acquire(bank,rows,labels)
