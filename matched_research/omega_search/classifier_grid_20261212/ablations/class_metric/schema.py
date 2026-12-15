"""Keep a stable key per mathematical rule. Positive scaling of a query preserves every dot-product ranking."""
BASE={'L':'k13_a0.25','G':'k0_a0.25'}
NORM={}
METRIC={}
for b,head in [('L','Local'),('G','Global')]:
    for inp in ['unit','raw']:
        for train in ['unit','raw']:
            for proto in ['unit','mean','sum']:
                k=f'nrm_{b}_{inp}_{train}_{proto}'
                NORM[k]=f'{head} · input {inp} · support {train} · prototype {proto}'
    for tag,label in [
        ('cov','Covariance · exact'),
        ('covm','Covariance + identity · ρ=0.1'),
        ('covs','Covariance + identity · ρ=1'),
        ('covunit','Covariance · normalize adjusted prototype'),
        ('diagcov','Diagonal covariance · exact'),
        ('diagm','Diagonal inverse · ρ=0.1'),
        ('diags','Diagonal inverse · ρ=1'),
        ('diagunit','Diagonal inverse · ρ=1 · normalize'),
        ('distm','Mahalanobis distance · diagonal · ρ=0.1'),
        ('dists','Mahalanobis distance · diagonal · ρ=1'),
        ('distb','Mahalanobis distance · diagonal · ρ=10'),
        ('prec0','Full inverse · ρ=0.01'),
        ('prec1','Full inverse · ρ=0.1'),
        ('prec2','Full inverse · ρ=1'),
        ('precunit','Full inverse · ρ=1 · normalize')
    ]:
        METRIC[f'metric_{b}_{tag}']=head+' · '+label
