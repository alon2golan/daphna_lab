"""Compress the previous calibrated predictions to one winner and one gap per target."""
import sys
import numpy as np
import resolved
from consensus_cpu import history as parent

RULES=['mean_unc','two_round']


def margin(rule,old,u,switched):
    if rule=='mean_unc':return (old+u)/2
    if rule=='two_round':
        return np.where(switched,1-np.abs(old-u)/2,(old+u)/2)
    raise ValueError(rule)


class TemporalProbe(resolved.Probe):
    prior=None

    def predict(self,ids):
        result=super().predict(ids)
        self.winner=result[1]
        return result

    def weights(self,method,ids):
        u=super().weights('calibrated',ids)
        if self.prior is None or method=='calibrated':
            w,flips=u,0
        else:
            old,previous=self.prior
            flips=self.winner!=previous
            w=margin(method,old,u,flips)
        self.prior=(u,self.winner)
        self.rows[-1].update(mean_multiplier=w.mean(),fraction_changed=np.mean(flips))
        return w


def history(b,c,m):
    return resolved.history(b,c,m,'temporal')


def lock():
    resolved.lock('temporal',RULES)
    for b in resolved.BANKS:
        for c in resolved.cases(b):
            ref=parent(b,c,'calibrated')
            for m in RULES:
                np.testing.assert_array_equal(history(b,c,m)[:200],ref[:200])


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        methods=sys.argv[3:] or ['calibrated',*RULES]
        assert set(methods).issubset(['calibrated',*RULES])
        resolved.generate(sys.argv[1],sys.argv[2],methods,'temporal',probe_class=TemporalProbe)
