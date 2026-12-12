"""Inductive prediction with one fitted slope per query, estimated on its training neighbors."""
import torch
from torch.nn import functional as F


def readouts(field, training_prior, query_prior, neighbors, weights):
    field = F.normalize(field.clamp_min(0), p=1, dim=1)
    outputs = {key: [] for key in ('zero', 'half', 'one', 'fitted', 'slope')}
    for ids, weight, query in zip(neighbors.split(128), weights.split(128), query_prior.split(128)):
        w = weight.unsqueeze(-1)
        p, g = training_prior[ids], field[ids]
        mean_p, mean_g = (w*p).sum(1), (w*g).sum(1)
        centered_p = p - mean_p[:, None]
        numerator = (w*centered_p*(g-mean_g[:, None])).sum((1, 2))
        denominator = (w*centered_p.square()).sum((1, 2))
        informative = denominator > torch.finfo(p.dtype).eps**2
        slope = torch.zeros_like(denominator)
        slope[informative] = (numerator[informative]/denominator[informative]).clamp(0, 1)
        change = query - mean_p
        for name, scores in (('zero', mean_g), ('half', mean_g + .5*change),
                             ('one', mean_g + change), ('fitted', mean_g + slope[:, None]*change)):
            outputs[name].append(scores)
        outputs['slope'].append(slope)
    return {key: torch.cat(pieces) for key, pieces in outputs.items()}


def check():
    prior = torch.tensor([[.2,.8], [.6,.4]])
    graph = torch.tensor([[.4,.6], [.6,.4]])
    test = torch.tensor([[.7,.3]])
    near = torch.tensor([[0,1]])
    w = torch.tensor([[.5,.5]])
    out = readouts(graph, prior, test, near, w)
    torch.testing.assert_close(out['slope'], torch.tensor([.5]))
    torch.testing.assert_close(out['fitted'], torch.tensor([[.65,.35]]))
    fixed = readouts(graph, prior[:1].expand_as(prior), test, near, w)
    torch.testing.assert_close(fixed['fitted'], fixed['zero'])
