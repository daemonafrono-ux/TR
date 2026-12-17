"""Small CPU-only utilities shared by the four preparation entry points."""

import hashlib
import os
from pathlib import Path
import sys

# Import this module before NumPy/SciPy, including when invoked via prepare_all.py.
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
SEEDS = (7, 42, 3407, 2025)
BATCH = "012_TEP_NoES100_EqualRel_A_4seeds"


def project_root(explicit=None):
    """Data may be symlinked to a separate storage volume unlike code and models."""
    if explicit is not None:
        return Path(explicit).absolute()
    entry = Path(sys.argv[0]).absolute()
    for path in (*entry.parents, Path.cwd(), Path.home() / "projects/TR"):
        if (path / "data/data_processed_v2").is_dir() and (path / "trcore/data.py").is_file():
            return path
    raise FileNotFoundError("Pass --project-root pointing to TR, including data and models.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(stage, destination):
    """Install a finished tree on the same filesystem. Never replace different data."""
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"Not a plain output directory: {destination}")
    if destination.exists() and any(destination.iterdir()):

        def inventory(root):
            result = {}
            for p in root.rglob("*"):
                if p.is_symlink() or not (p.is_file() or p.is_dir()):
                    raise FileExistsError(f"Unexpected path in existing output: {p}")
                result[p.relative_to(root)] = digest(p) if p.is_file() else None
            return result

        if inventory(stage) != inventory(destination):
            raise FileExistsError(
                f"Refusing to replace different data at {destination}. Choose a fresh directory."
            )
        return "identical"
    stage.rename(destination)
    return "created"
