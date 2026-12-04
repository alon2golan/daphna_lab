"""Device selection with early CUDA availability validation."""
import torch


def resolve_device(value: str = "cpu") -> torch.device:
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"invalid device {value!r}; use cpu, cuda, or cuda:<index>") from exc
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported device {device}; use cpu, cuda, or cuda:<index>")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"CUDA device {device} requested but CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is unavailable; found {torch.cuda.device_count()} device(s)")
    return device
