"""Waveform-level fine-tuning and CLS-AL shadow training for official adapters."""
from __future__ import annotations

import copy
import numpy as np

from .classifier import _loss, build_head, seed_everything
from .data.audio_io import load_audio, slice_audio, window_audio


def _windows(adapter, record: dict, preprocessing: dict):
    waveform = load_audio(record["audio_path"], adapter.sample_rate,
                          channel_mode=preprocessing.get("channel_mode", "mean"))
    if "start_seconds" in record and "end_seconds" in record:
        waveform = slice_audio(waveform, adapter.sample_rate, float(record["start_seconds"]),
                               float(record["end_seconds"]))
    seconds = float(preprocessing.get("window_seconds", adapter.window_seconds))
    if adapter.name == "ssast" and seconds != adapter.window_seconds:
        raise ValueError(f"SSAST adapter was built for {adapter.window_seconds:g}-second windows, "
                         f"but preprocessing.window_seconds is {seconds:g}")
    return window_audio(waveform, adapter.sample_rate, seconds,
                        pad_mode=preprocessing.get("pad_mode", "constant"))


class _AudioSpec:
    """Picklable subset of an adapter that ``_windows`` needs (no model weights)."""

    def __init__(self, adapter):
        self.name = adapter.name
        self.sample_rate = adapter.sample_rate
        self.window_seconds = adapter.window_seconds


class _WindowDataset:
    """Map-style dataset: position -> windows of one manifest record."""

    def __init__(self, spec: _AudioSpec, records: list[dict], indices, preprocessing: dict):
        self.spec, self.records, self.preprocessing = spec, records, preprocessing
        self.indices = [int(index) for index in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position: int):
        return _windows(self.spec, self.records[self.indices[position]], self.preprocessing)


def _window_batches(adapter, records, indices, preprocessing, batch_size: int, num_workers: int):
    """Yield per-batch lists of window lists, loading audio in DataLoader workers."""
    dataset = _WindowDataset(_AudioSpec(adapter), records, indices, preprocessing)
    if num_workers <= 0:
        for start in range(0, len(dataset), batch_size):
            yield [dataset[position] for position in range(start, min(start + batch_size, len(dataset)))]
        return
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=list, persistent_workers=False)
    yield from loader


def encode_records(adapter, records: list[dict], indices: np.ndarray, preprocessing: dict,
                   encoder=None, batch_size: int = 16, num_workers: int = 0) -> np.ndarray:
    """Compute one mean-pooled representation per indexed manifest record.

    With ``num_workers > 0`` audio decoding and resampling run in DataLoader
    workers so I/O overlaps GPU encoding; results are identical either way.
    """
    import torch
    model = encoder if encoder is not None else adapter.model
    model.eval()
    output = []
    with torch.inference_mode():
        for batch in _window_batches(adapter, records, indices, preprocessing, batch_size, num_workers):
            batch_indices = batch
            windows, owners = [], []
            for owner, chunks in enumerate(batch):
                windows.extend(chunks); owners.extend([owner] * len(chunks))
            waves = torch.stack(windows).to(adapter.device, dtype=torch.float32)
            features = adapter.encode_tensor(waves, encoder=model)
            owner_tensor = torch.as_tensor(owners, dtype=torch.long, device=features.device)
            pooled = torch.zeros((len(batch_indices), features.shape[-1]), dtype=features.dtype, device=features.device)
            pooled.index_add_(0, owner_tensor, features)
            counts = torch.bincount(owner_tensor, minlength=len(batch_indices)).clamp_min(1).unsqueeze(1)
            output.append(pooled / counts)
    return torch.cat(output, dim=0) if output else torch.empty((0, 0), device=adapter.device)


def _spec_augment(adapter, waves, augment: dict):
    """SSAST's training-time augmentation (``src/dataloader.py``), applied per clip.

    The official loader masks the raw fbank with zeros, normalizes, then adds uniform
    noise and rolls in time. Here the adapter already returns a normalized fbank, so the
    masks fill with the normalized image of zero, ``-mean / (2 * std)``: the result is the
    same as the official order.
    """
    import torch
    import torchaudio
    if adapter.name != "ssast":
        raise ValueError("training.spec_augment is implemented for SSAST only (BEATs computes its "
                         "fbank inside the model)")
    fbank = adapter.featurize(waves.detach().cpu()).cpu()
    freqm, timem = int(augment.get("freqm", 0)), int(augment.get("timem", 0))
    fill = -adapter.norm_mean / (2 * adapter.norm_std)
    out = []
    for item in fbank:  # (frames, mel)
        spec = item.transpose(0, 1).unsqueeze(0)  # (1, mel, frames)
        if freqm: spec = torchaudio.transforms.FrequencyMasking(freqm)(spec, mask_value=fill)
        if timem: spec = torchaudio.transforms.TimeMasking(timem)(spec, mask_value=fill)
        item = spec.squeeze(0).transpose(0, 1)
        if augment.get("noise"):
            item = item + torch.rand(item.shape[0], item.shape[1]) * np.random.rand() / 10
            item = torch.roll(item, np.random.randint(-10, 10), 0)
        out.append(item)
    return torch.stack(out).to(adapter.device)


def _encode_training_batch(adapter, records, selected, preprocessing, augment: dict | None = None):
    import torch
    windows, owners = [], []
    for owner, index in enumerate(selected):
        chunks = _windows(adapter, records[int(index)], preprocessing)
        windows.extend(chunks); owners.extend([owner] * len(chunks))
    waves = torch.stack(windows).to(adapter.device, dtype=torch.float32)
    features = adapter.encode_tensor(_spec_augment(adapter, waves, augment) if augment else waves)
    owner_tensor = torch.as_tensor(owners, dtype=torch.long, device=features.device)
    pooled = torch.zeros((len(selected), features.shape[-1]), dtype=features.dtype, device=features.device)
    pooled = pooled.index_add(0, owner_tensor, features)
    counts = torch.bincount(owner_tensor, minlength=len(selected)).clamp_min(1).unsqueeze(1)
    return pooled / counts


def build_finetune_head(input_dim: int, output_dim: int, config: dict, device: str):
    """Task head for ``fine_tune``; ``head_layernorm: true`` gives SSAST's ``mlp_head``
    (LayerNorm then the usual head, a single Linear when ``hidden_sizes`` is empty)."""
    import torch
    head = build_head(input_dim, output_dim, config, device)
    if config.get("head_layernorm"):
        head = torch.nn.Sequential(torch.nn.LayerNorm(input_dim), *head).to(device)
    return head


def _epoch_lr(config: dict, epoch: int) -> float:
    """Learning rate for 0-based ``epoch``.

    ``lr_scheduler: {start, step, decay}`` is SSAST's MultiStepLR with milestones
    ``range(start, 1000, step)`` stepped once per epoch: the rate is multiplied by
    ``decay`` after every milestone already passed.
    """
    lr = float(config.get("learning_rate", 1e-5))
    schedule = config.get("lr_scheduler")
    if not schedule:
        return lr
    start, step = int(schedule.get("start", 0)), int(schedule.get("step", 1))
    passed = 0 if epoch < start else (epoch - start) // step + 1
    return lr * float(schedule.get("decay", 1.0)) ** passed


def _make_optimizer(params, config: dict):
    import torch
    name = str(config.get("optimizer", "adamw")).lower()
    lr = float(config.get("learning_rate", 1e-5))
    weight_decay = float(config.get("weight_decay", 1e-4))
    betas = tuple(float(value) for value in config.get("betas", (0.9, 0.999)))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=betas)
    raise ValueError("training.optimizer must be adamw or adam")


def _deepcopy_module(model):
    """``copy.deepcopy`` that also works for modules using legacy ``nn.utils.weight_norm``.

    Legacy weight norm caches the recomputed ``weight`` as a non-leaf tensor after each
    forward pass, and torch refuses to deepcopy non-leaf tensors (BEATs' ``pos_conv``).
    The hook recomputes that attribute before every forward pass, so detaching the cached
    copy first changes nothing but makes the module copyable.
    """
    from torch.nn.utils.weight_norm import WeightNorm
    for module in model.modules():
        for hook in module._forward_pre_hooks.values():
            if isinstance(hook, WeightNorm) and hook.name in module.__dict__:
                setattr(module, hook.name, getattr(module, hook.name).detach())
    return copy.deepcopy(model)


def _clone_shadow(adapter, head):
    clone = copy.copy(adapter)
    clone.model = _deepcopy_module(adapter.model).eval()
    clone_head = copy.deepcopy(head).eval()
    for param in clone.model.parameters(): param.requires_grad_(False)
    return clone, clone_head


def _ema(shadow_encoder, shadow_head, adapter, head, alpha: float):
    import torch
    with torch.no_grad():
        for target, source in zip(shadow_encoder.model.parameters(), adapter.model.parameters()):
            target.mul_(alpha).add_(source, alpha=1 - alpha)
        for target, source in zip(shadow_head.parameters(), head.parameters()):
            target.mul_(alpha).add_(source, alpha=1 - alpha)


def fit_finetune(adapter, records: list[dict], selected: list[int], targets: np.ndarray,
                 output_dim: int, objective: dict, config: dict, preprocessing: dict,
                 seed: int, head=None, shadows=None, optimizer_state=None,
                 start_epoch: int = 0, checkpoint_callback=None, rng_state=None,
                 make_shadows: bool = False):
    """Fine-tune the selected pretrained encoder and task head on revealed labels.

    EMA shadow copies of the encoder and head are kept only for CLS-AL
    (``make_shadows=True`` or ``shadows`` given); other methods never pay for them.
    New shadows start as copies of the model *before* this training run (f_L and f_S
    then diverge through their EMA rates); shadows passed in keep averaging. The caller
    passes ``shadows=None`` whenever it resets the model, so they reset with it.
    """
    import torch
    seed_everything(seed)
    adapter.model.train()
    if head is None:
        head = build_finetune_head(int(config["embedding_dim"]), output_dim, config, adapter.device)
    if shadows is None and make_shadows:
        shadows = (*_clone_shadow(adapter, head), *_clone_shadow(adapter, head))
    head.train()
    train_targets = torch.as_tensor(targets, device=adapter.device)
    optimizer = _make_optimizer(list(adapter.model.parameters()) + list(head.parameters()), config)
    augment = config.get("spec_augment") or None
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    if rng_state is not None:
        import random
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng_state["cuda"])
    batch_size = int(config.get("batch_size", 8))
    # Gradient accumulation: an optimizer step still covers ``batch_size`` clips, but the
    # encoder only ever holds ``micro_batch_size`` of them in memory at once.
    micro_batch_size = int(config.get("micro_batch_size") or batch_size)
    if batch_size < 1 or micro_batch_size < 1:
        raise ValueError("training.batch_size and training.micro_batch_size must be positive")
    micro_batch_size = min(micro_batch_size, batch_size)
    mean_loss = objective.get("reduction", "mean") == "mean"
    total_epochs = int(config.get("epochs", 1))
    position: dict[int, int] = {}
    for offset, index in enumerate(selected):
        position.setdefault(int(index), offset)  # first occurrence, as list.index did
    for epoch in range(start_epoch, total_epochs):
        adapter.model.train(); head.train()
        for group in optimizer.param_groups:
            group["lr"] = _epoch_lr(config, epoch)
        # A fresh order every epoch (the official loaders shuffle each epoch); seeded by
        # (seed, epoch), so a resumed run sees the same orders.
        order = np.random.default_rng([seed, epoch]).permutation(selected)
        for start in range(0, len(order), batch_size):
            batch_ids = order[start:start + batch_size].tolist()
            optimizer.zero_grad(set_to_none=True)
            for micro_start in range(0, len(batch_ids), micro_batch_size):
                micro_ids = batch_ids[micro_start:micro_start + micro_batch_size]
                features = _encode_training_batch(adapter, records, micro_ids, preprocessing, augment)
                y = train_targets[torch.as_tensor([position[int(i)] for i in micro_ids], device=adapter.device)]
                loss = _loss(head(features), y, objective)
                if mean_loss and len(micro_ids) != len(batch_ids):
                    loss = loss * (len(micro_ids) / len(batch_ids))  # sum of parts = full-batch mean
                loss.backward()
                del features, loss
            optimizer.step()
        if shadows is not None:
            _ema(shadows[0], shadows[1], adapter, head, float(config.get("cls_alpha_long", 0.99)))
            _ema(shadows[2], shadows[3], adapter, head, float(config.get("cls_alpha_short", 0.85)))
        if checkpoint_callback is not None and ((epoch + 1) % 5 == 0 or epoch + 1 == total_epochs):
            shadow_state = None
            if shadows is not None:
                shadow_state = {"long_backbone": shadows[0].model.state_dict(),
                                "long_head": shadows[1].state_dict(),
                                "short_backbone": shadows[2].model.state_dict(),
                                "short_head": shadows[3].state_dict()}
            import random
            checkpoint_callback({"backbone": adapter.model.state_dict(), "head": head.state_dict(),
                                 "shadows": shadow_state, "optimizer": optimizer.state_dict(),
                                 "epoch": epoch + 1,
                                 "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                                               "torch": torch.get_rng_state(),
                                               "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}})
    adapter.model.eval(); head.eval()
    return head, shadows


def predict_records(adapter, head, records: list[dict], indices: np.ndarray, preprocessing: dict,
                    objective: dict, batch_size: int = 8, encoder=None, head_override=None,
                    num_workers: int = 0):
    from .classifier import predict
    features = encode_records(adapter, records, indices, preprocessing, encoder=encoder,
                              batch_size=batch_size, num_workers=num_workers)
    return predict(head_override if head_override is not None else head, features, objective, adapter.device)
