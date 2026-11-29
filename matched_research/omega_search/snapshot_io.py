"""Materialize the frozen input bytes before using the released snapshot builder."""
from pathlib import Path
import shutil


def use_copied_inputs(inputs):
    original = inputs.snapshot

    def snapshot(root, destination, plan, task, selected, observed, remaining):
        destination = Path(destination)
        if not (destination / "preparation.json").is_file():
            for name in inputs.COMMON_FILES:
                target = destination / name
                if not target.exists():
                    target.parent.mkdir(exist_ok=True, parents=True)
                    temporary = target.with_suffix(target.suffix + ".copying")
                    shutil.copyfile(Path(root) / "inputs" / name, temporary)
                    temporary.replace(target)
        return original(root, destination, plan, task, selected, observed, remaining)

    inputs.snapshot = snapshot
