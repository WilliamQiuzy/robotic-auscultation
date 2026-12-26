"""Read only the numeric data from pinned public research archives."""

import hashlib
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ARCHIVES = {
    "stage": (
        "https://k-tanaka.me/misc/dataset-cvpr17.tar.gz",
        "bb24c74b8c8fb8d0bf76829fd46cd3d7d50f70f4d53e7f44ecb617f5629c1a50",
    ),
    "S3": (
        "https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/S3.zip",
        "53f3c097efaa9b06b00cef5d7ec99c3feb45f0647b97968e58b0fff0a948da5c",
    ),
    "S4": (
        "https://lttm.dei.unipd.it/paper_data/MPI_CNN/real_dataset.zip",
        "ff43b1c955276d9f06c6203f45cc248d1f96212633a17bbc5dbd22587c1db7ad",
    ),
    "S5": (
        "https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/S5.zip",
        "573a0c6d086a2f330dfcae0869b38ca5d90d3f30b3d12ccd5bfa0fc1a99037f4",
    ),
}


def verify(folder, name):
    url, digest = ARCHIVES[name]
    path = Path(folder) / url.rsplit("/", 1)[-1]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Archive mismatch for {name}")
    return path


@dataclass(frozen=True)
class Scene:
    depth: np.ndarray
    amplitude: np.ndarray
    reference: np.ndarray


def scenes(folder, name):
    if name not in ("S3", "S4", "S5"):
        raise ValueError(name)
    root = "real_dataset" if name == "S4" else name
    with zipfile.ZipFile(verify(folder, name)) as z:

        def read(file, key):
            with z.open(f"{root}/{file}.mat") as src:
                v = np.asarray(loadmat(src, variable_names=[key])[key], dtype=float)
            if v.shape != (239, 320):
                raise ValueError("Unexpected sensor grid")
            return v

        result = []
        for i in range(8):
            prefix = f"scene_{i:03}"
            d = np.stack([read(f"{prefix}_MHz{freq}_depth", "depth") for freq in (20, 50, 60)])
            a = read(f"{prefix}_MHz60_amplitude", "amplitude")
            truth = read(f"ground_truth/{prefix}_depth", "depth_GT_radial")
            result.append(Scene(d * 1000, a, truth * 1000))
    return result


PILOT = ("alumi", "wood", "copper", "paper", "pvc")
MATERIALS = (
    *PILOT,
    "ceramic",
    "plaster",
    "blackpaper",
    "cork",
    "mdf",
    "bamboo",
    "cardboard",
    "fabric",
    "fakeleather",
    "leather",
    "carpet",
    "polystyrene",
    "epvc",
    "silicone",
    "pp",
    "acryl",
    "acryl3mm",
    "acryl2mm",
    "acryl1mm",
    "whiteglass",
    "sponge",
)
MHZ = np.array([80.0, 16.0, 120.0])
PERIOD = 300000 / (2 * MHZ)


def stage(folder, materials):
    """Read phase in archive channel order and convert it to millimeters."""
    with tarfile.open(verify(folder, "stage"), "r:gz") as archive:
        # Read the gzip stream once, without extracting files or running bundled scripts.
        samples = {}
        selected = {f"{m}{i:02}" for m in materials for i in range(13)}
        for member in archive:
            parts = member.name.split("/")
            if not member.isfile():
                continue
            if member.name == "open_dataset/pulse_bins.dat":
                key = "pulse"
            elif (
                len(parts) == 4
                and parts[2] in selected
                and parts[3].startswith(("phase_depth_", "accumurate_depth"))
            ):
                key = (parts[2], parts[3][:-4])
            else:
                continue
            if member.size != 1700 * 8:
                raise ValueError("Unexpected stage array")
            samples[key] = np.frombuffer(archive.extractfile(member).read(), dtype="<f8")
    if not np.array_equal(samples["pulse"], 40 * np.arange(1700)):
        raise ValueError("Stage increment changed")
    result = {}
    for key in sorted(selected):
        phase = np.stack([samples[key, f"phase_depth_{j}"] for j in range(3)])
        depth = phase * PERIOD[:, None] / (2 * np.pi)
        depth[:, samples[key, "accumurate_depth"] <= 0] = np.nan
        result[key] = depth
    return result
