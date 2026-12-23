import argparse

import pytest
from data_prep import build


def test_parse_maps():
    assert build.parse_maps("") == list(build.BUILDERS)
    assert build.parse_maps("bayestar2019, csfd") == ["bayestar2019", "csfd"]


@pytest.mark.parametrize("value", ["nope", "csfd,", "CSFD"])
def test_parse_maps_rejects_incorrect_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="unknown map"):
        build.parse_maps(value)


def test_main_builds_only_selected_maps(tmp_path, monkeypatch):
    built = []
    for name in build.BUILDERS:
        monkeypatch.setitem(
            build.BUILDERS, name, lambda out, name=name: built.append((name, out))
        )
    monkeypatch.setattr("sys.argv", ["build", "--out", str(tmp_path), "--maps", "csfd"])
    build.main()
    assert built == [("csfd", tmp_path)]
