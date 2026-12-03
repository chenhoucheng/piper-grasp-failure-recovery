"""Read compiled models through VFS for Unicode Windows archive paths."""
from pathlib import Path
import mujoco


def load_model(path):
    path=Path(path)
    if str(path).isascii():return mujoco.MjModel.from_binary_path(str(path))
    return mujoco.MjModel.from_binary_path('compiled_model.mjb',assets={'compiled_model.mjb':path.read_bytes()})
