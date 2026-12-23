from __future__ import annotations

import os

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from dustmaps.sfd import SFDQuery
from integration_tests.utils import api_values, coordinates


def hemisphere_edges() -> list[tuple[float, float]]:
    """Both Galactic poles, and points hugging either side of the equator."""

    lon = np.arange(0.0, 360.0, 15.0)
    l_deg = np.concatenate([lon, lon, [0.0, 0.0]])
    b_deg = np.concatenate(
        [np.full(lon.size, 1e-6), np.full(lon.size, -1e-6), [90.0, -90.0]]
    )
    icrs = SkyCoord(l_deg * u.deg, b_deg * u.deg, frame="galactic").icrs
    return list(zip(icrs.ra.deg.tolist(), icrs.dec.deg.tolist()))


def test_sfd_matches_dustmaps() -> None:
    server_url = os.environ["DUSTMAPS_API_URL"]
    sample = coordinates() + hemisphere_edges()
    ra, dec = np.transpose(sample)
    query = SFDQuery(map_dir=os.environ["SFD_DIR"])
    expected = query(SkyCoord(ra * u.deg, dec * u.deg, frame="icrs"))
    actual = np.asarray(api_values(server_url, sample, "sfd"))

    assert np.all(np.isfinite(actual))
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-9)
