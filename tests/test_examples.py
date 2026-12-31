"""The example trajectories give what their README says."""
from pathlib import Path

import pytest

from braggwater import cli

HERE = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize("name,frames,event,forks", [("sc_melting", 30, "frame 180: melted", 0),
                                                     ("cu3au_disordering", 90, "frame 1260: order", 0),
                                                     ("ni3al_shear", 10, "frame 200: shape", 5)])
def test_example(name, frames, event, forks, capsys):
    path = HERE / f"{name}.extxyz.xz"
    if not path.exists():
        pytest.skip("examples are not part of the source distribution")
    assert cli.main([str(path), "--frames", str(frames), "--strict"]) == 1
    out = capsys.readouterr().out
    assert event in out and f"1 events, {forks} forks" in out
