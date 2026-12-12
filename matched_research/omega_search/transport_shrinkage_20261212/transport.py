"""Inductive, training-pool adaptation of the released PT-MAP classifier."""
import torch
import torch.nn.functional as F


ARMS = ('parent', 'half', 'three_quarters', 'reliability')
INVERSE_TEMPERATURE = 10.
DAMPING = .2


def initial_transform(x, power):
    if power:
        x = torch.sqrt(x + 1e-6)
    return F.normalize(x, dim=1)


def prepare(train, test, indices):
    mask = torch.ones(len(train), dtype=torch.bool, device=train.device)
    mask[indices] = False
    labeled = train[indices]
    unlabeled = train[mask]
    mean = unlabeled.mean(0)
    return (F.normalize(labeled - labeled.mean(0), dim=1),
            F.normalize(unlabeled - mean, dim=1), F.normalize(test - mean, dim=1))


def logits(x, centers):
    squared = x.square().sum(1, keepdim=True) + centers.square().sum(1) - 2 * (x @ centers.T)
    return -INVERSE_TEMPERATURE * squared


def transport(x, centers):
    """The released alternating row/column normalization, factored into two diagonal scalings."""
    kernel = logits(x, centers).exp()
    kernel /= kernel.sum()
    column_mass = len(x) / len(centers)
    right = torch.ones(len(centers), device=x.device, dtype=x.dtype)
    row_sum = kernel.sum(1)
    for iteration in range(1, 1001):
        left = (kernel @ right).reciprocal()
        right = column_mass / (kernel.T @ left)
        next_sum = left * (kernel @ right)
        difference = (row_sum - next_sum).abs().max().item()
        row_sum = next_sum
        if difference <= 1e-6:
            break
    if iteration == 1000:
        raise RuntimeError('Released transport solver reached its iteration cap')
    plan = (kernel * left[:, None]) * right
    log_dual = right.log()
    return plan, log_dual - log_dual.mean(), iteration


def fit(labeled, unlabeled, labels, arm, *, trace=None):
    classes, inv, counts = torch.unique(labels, sorted=True, return_inverse=True, return_counts=True)
    counts = counts.to(labeled.dtype)
    means = torch.zeros(len(classes), labeled.shape[1], device=labeled.device, dtype=labeled.dtype)
    means.index_add_(0, inv, labeled)
    means /= counts[:, None]
    dof = len(labels) - len(classes)
    var = (labeled - means[inv]).square().sum() / dof if dof else labeled.new_tensor(1.)
    centers = means.clone()
    n_iter = 0
    for epoch in range(20):
        plan, _, it = transport(unlabeled, centers)
        mass = plan.sum(0)
        soft = plan.T @ unlabeled / mass[:, None]
        discrepancy = (means - soft).square().sum(1)
        if arm == 'parent':
            fraction = mass / (mass + counts)
        elif arm == 'half' or arm == 'three_quarters':
            fraction = torch.full_like(counts, .5 if arm == 'half' else .75)
        elif arm == 'reliability':
            fraction = torch.where(discrepancy == 0, 1., (var / counts) / discrepancy).clamp(0, 1)
        else:
            raise ValueError(arm)
        estimate = means + fraction[:, None] * (soft - means)
        centers = centers + DAMPING * (estimate - centers)
        if trace is not None:
            trace.append(centers.clone())
        n_iter = max(n_iter, it)
    final_plan, dual, it = transport(unlabeled, centers)
    row_error = (final_plan.sum(1) - 1).abs().max().item()
    col_error = (final_plan.sum(0) / (len(unlabeled) / len(means)) - 1).abs().max().item()
    if max(row_error, col_error) > 2e-4 or not torch.isfinite(centers).all():
        raise ValueError(f'Transport mass residuals {row_error:g}, {col_error:g}')
    stats = dict(pooled_variance=var.item(), represented_classes=len(classes),
                 transport_iterations=max(n_iter, it), max_row_error=row_error,
                 max_relative_col_error=col_error, mean_fraction=fraction.mean().item())
    return classes, centers, dual, fraction, stats


def predict(x, classes, centers, dual):
    return classes[(logits(x, centers) + dual).argmax(1)]
