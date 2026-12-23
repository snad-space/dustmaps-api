"""Prepare the SFD map for the Rust service."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from dustmaps.fetch_utils import download_and_verify

from .npy import valid_array

# Byte-identical mirror of the original release (doi:10.7910/DVN/EWCNL5);
# the Dataverse API rejects some automated clients with HTTP 403.
SFD_URL = (
    "https://github.com/kbarbary/sfddata/raw/"
    "7a5fe7fadf086561ba4748756e59a4c51d0ec632/{name}"
)
# Hemispheres in the order they are stored in the output array.
SFD_SOURCES = (
    ("SFD_dust_4096_ngp.fits", "6f3a89528bba7d1b7bd55838da86b639"),
    ("SFD_dust_4096_sgp.fits", "60f7c43d51bccaff82961de3e9f9e789"),
)
SFD_SIZE = 4096
OUTPUT_NAME = "sfd_ebv.npy"


def _valid_output(path: Path) -> bool:
    return valid_array(
        path, (len(SFD_SOURCES), SFD_SIZE, SFD_SIZE), np.dtype(np.float32)
    )


def _download_sources(raw_dir: Path) -> list[Path]:
    """Fetch the raw maps, reusing files already in `raw_dir` if they verify."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for name, md5 in SFD_SOURCES:
        source = raw_dir / name
        download_and_verify(SFD_URL.format(name=name), md5, str(source))
        sources.append(source)
    return sources


def _read(source: Path) -> np.ndarray:
    with fits.open(source, memmap=True) as hdul:
        values = hdul[0].data
        if values is None or values.shape != (SFD_SIZE, SFD_SIZE):
            shape = None if values is None else values.shape
            raise RuntimeError(
                f"expected a {SFD_SIZE}x{SFD_SIZE} SFD image in {source}, got {shape}"
            )
        return np.asarray(values, dtype=np.float32)


def build(out_dir: Path) -> Path:
    destination = out_dir / OUTPUT_NAME
    if _valid_output(destination):
        return destination

    values = np.stack([_read(path) for path in _download_sources(out_dir / "raw")])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(destination, values, allow_pickle=False)
    if not _valid_output(destination):
        raise RuntimeError(f"wrote an invalid NPY file: {destination}")
    return destination
