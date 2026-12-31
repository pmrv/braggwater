"""The example trajectories give what their README says."""
from pathlib import Path

import pytest

from braggwater import cli

HERE = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize("name,frames,event,forks", [("sc_melting", 30, "frame 180: melted", 0),
                                                     ("cu3au_disordering", 90, "frame 1260: order", 0),
                                                     ("zr_cooling", 10, "frame 180: shape+symmetry+order", 4),
                                                     ("al_pressure", 10, None, 0),
                                                     ("pdpt_exchange", 90, None, 0),
                                                     ("ni3al_shear", 10, "frame 200: shape", 5),
                                                     ("cu_stretch", 10, "frame 220: shape", 5)])
def test_example(name, frames, event, forks, capsys):
    path = HERE / f"{name}.extxyz.xz"
    if not path.exists():
        pytest.skip("examples are not part of the source distribution")
    assert cli.main([str(path), "--frames", str(frames), "--strict"]) == bool(event)
    out = capsys.readouterr().out
    assert (event or "") in out and f"{int(bool(event))} events, {forks} forks" in out
