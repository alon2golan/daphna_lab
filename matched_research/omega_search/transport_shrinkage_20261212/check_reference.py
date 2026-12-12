"""Compare with the authors' functions, using the supported reduced-QR name and chosen device."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import torch

from transport import fit, initial_transform, predict, prepare, transport


PIN = '1a5bbc73fb1d7beb76a29121adcb3ba7cb0da94f7852ed80ae5dde176486840c'


def validate(source, device='cpu'):
    source = Path(source)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == PIN
    ref = {'torch': torch}
    code = source.read_text()
    for node in ast.parse(code).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            piece = ast.get_source_segment(code, node)
            piece = piece.replace('torch.qr(', 'torch.linalg.qr(')
            if device == 'cpu':
                piece = piece.replace('.cuda()', ".to('cpu')")
            exec(compile(piece, str(source), 'exec'), ref)
    shots, queries, classes, dim = 5, 15, 5, 31
    torch.manual_seed(154)
    raw = (.2 + torch.rand((shots + queries) * classes, dim)).to(device)
    labels = torch.arange(classes, device=device).repeat(shots + queries)
    n = shots * classes
    ref.update(n_runs=1, n_ways=classes, n_shot=shots, n_queries=queries, n_usamples=queries*classes,
               n_lsamples=n, n_nfeat=dim, labels=labels[None])
    qr = ref['QRreduction']((raw + 1e-6).sqrt()[None])
    y_ref = ref['centerDatas'](ref['scaleEachUnitaryDatas'](qr))
    ref['ndatas'] = y_ref
    reference = ref['GaussianModel'](classes, 10.)
    reference.initFromLabelledDatas()
    optimizer = ref['MAP'](.2)
    hard, soft, test = prepare(initial_transform(raw, True), initial_transform(raw[n:], True),
                               torch.arange(n, device=device))
    own_trace = []
    seen, centers, dual, _, _ = fit(hard, soft, labels[:n], 'parent', trace=own_trace)
    largest = 0.
    for current in own_trace:
        optimizer.performEpoch(reference)
        own_dist = torch.cdist(soft, current).square()
        src_dist = torch.cdist(y_ref[0, n:], reference.mus[0]).square()
        largest = max(largest, (own_dist - src_dist).abs().max().item())
    plan = reference.getProbas()[0, n:]
    own, _, _ = transport(soft, centers)
    err = (own - plan).abs().max().item()
    assert largest < 1e-4 and err < 1e-4
    assert torch.equal(plan.argmax(1), predict(test, seen, centers, dual))
    singleton = fit(hard[:3], soft, torch.arange(3, device=device), 'reliability')
    assert singleton[-1]['pooled_variance'] == 1 and torch.isfinite(singleton[3]).all()
    return dict(sha256=PIN, upstream_commit='4ee7cc6e196c52b62c6c1115d895d5f149aa753e',
                device=device, qr_api='torch.linalg.qr(reduced)', iterations=20, max_squared_distance_error=largest,
                max_final_transport_error=err, exact_argmax_count=len(soft), all_singleton_check=True)


if __name__ == '__main__':
    proof = validate(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else 'cpu')
    print(json.dumps(proof, indent=2))
