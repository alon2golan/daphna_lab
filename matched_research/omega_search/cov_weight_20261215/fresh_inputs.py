from pathlib import Path
from itertools import product

CACHE = Path('/private/tmp/cov-fresh-20261215')
DRAWS = (2026121201,2026121202)
BANKS = ('byol','simclr','imagenet50')
SYMMETRIC = ('sym20','sym30','sym40','sym50')
U = ('uherding','released_uherding')


def locations(d,b,c):
    orders = Path('prototype_paper_controls_20261211/fresh')/str(d)/b/'orders'/c
    if b=='imagenet50':
        vector = Path('prototype_maxherding_20261211/confirmation')/str(d)/b/'inputs'/f'{c}.npy'
        history = Path('prototype_fresh_imagenet_npc_20261211')/str(d)/'npc_reference'/c/'npc'
    else:
        base = Path('prototype_fresh_draws_20261211')/str(d)
        vector = base/f'{c}.npy'
        history = base/b/'runs'/c/'npc'
    return vector, orders, history


if __name__=='__main__':
    paths=set()
    for d,b,c in product(DRAWS,BANKS,SYMMETRIC):
        vector, orders, history = locations(d,b,c)
        paths.add(vector)
        paths.update(orders/f'{method}.npz' for method in U)
        for budget in range(100,1401,100):
            paths.update(history/'fits'/f'{budget:05d}'/fn for fn in ('fit_inputs.npz','baseline_result.json'))
    CACHE.mkdir(exist_ok=True)
    (CACHE/'files.txt').write_text(''.join(str(f)+'\n' for f in sorted(paths)))
