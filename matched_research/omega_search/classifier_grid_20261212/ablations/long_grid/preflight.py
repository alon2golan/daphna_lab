"""Validate each original NPC snapshot before submitting long continuations."""
from common import *
import torch,sys
def run():
    for i,(b,c) in enumerate(TASKS):
        m,el=checked(b)
        src=P/'classifier_grid_20261212/npc'/b
        meta=read(src/'manifest.json')
        cli=meta['source_cli'][c]
        f=Path(cli[1]).parent/'fits'/('01500' if b=='imagenet50' and c=='asym50' else '02000')
        prev=read(f/'baseline_result.json')
        data=arr(f/'fit_inputs.npz',prev['fit_inputs_sha256'])
        prior,mask=[data[k] for k in ['acquired_indices','base_keep']]
        assert mask.dtype==bool and mask.sum()==prev['kept']
        y=arr(*m['annotations'][c])[el]
        np.testing.assert_array_equal(y[prior],data['observed_labels'])
        index=arr(src/'retained'/f'{c}.npz',meta['retained_sha256'][c])
        np.testing.assert_array_equal(prior[mask],index['local_'+str(len(prior))])
        state=torch.load(f/'fit_state.pt',map_location='cpu',weights_only=True)
        assert {'model','optimizer','rng'}<=state.keys()
        print(i,b,c,len(prior),len(prior[mask]))
if __name__=='__main__':run()
