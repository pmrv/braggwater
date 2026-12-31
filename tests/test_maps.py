import numpy as np
import pytest
from ase.build import bulk
from ase.io import write
from test_mutations import FCC, rattled, run

from braggwater import Map, Monitor, cli

L12 = bulk("Ni", cubic=True, a=3.57)
L12.numbers[0] = 13
L12 = L12 * (5, 5, 5)
A = 2 * np.pi * (1 / 4) ** (1 / 3)


def strained(n=54):
    return list(rattled(L12, n, u=.05, cell=lambda x: np.diag([1, 1, 1 + .06 * x])))


def test_superlattice_peaks_show_per_pair_only():
    m = run(strained(18)).map
    assert m.channels == ["all", "Al-Al", "Al-Ni", "Ni-Ni"] and m["all"].shape == (2, 240) and list(m.frame) == [0, 9]
    at = np.abs(m.q - A).argmin() + np.arange(-2, 3)             # (100)
    top = {n: np.abs(m[n]).max() for n in m.channels}
    assert np.abs(m["all"][0, at]).max() < .02 * top["all"]
    assert m["Al-Al"][0, at].max() > .1 * top["Al-Al"] and m["Al-Ni"][0, at].min() < -.1 * top["Al-Ni"]


def test_matches_the_unbinned_slice():
    m = Monitor(frames=9)
    for a in strained(9):
        m.update(a)
    sl = m.ref
    np.testing.assert_allclose(m.map["Al-Ni"][0], sl.profile("T", 1), atol=1e-3)
    np.testing.assert_allclose(m.map.elastic["all"][0], sl.profile("E"), atol=1e-3)


def test_saved_map_is_the_same(tmp_path):
    m = run(strained())
    m.map.save(tmp_path / "a.npz")
    b = Map.load(tmp_path / "a.npz")
    assert b.channels == m.map.channels and len(b) == 6
    for n in b.channels:
        np.testing.assert_array_equal(b[n], m.map[n])
        np.testing.assert_array_equal(b.elastic[n], m.map.elastic[n])
    np.testing.assert_array_equal(b.distance, [r["distance"] for r in m.history])
    assert m.events and [(e.frame, e.kinds) for e in b.events] == [(e.frame, e.kinds) for e in m.events]
    assert m.forks and [f.q for f in b.forks] == [f.q for f in m.forks]


def test_element_that_appears_later_is_zero_before():
    fr = list(rattled(FCC, 18))
    for a in fr[9:]:
        a.numbers[::2] = 28
    m = run(fr).map
    assert not m["Ni-Ni"][0].any() and m["Ni-Ni"][1].any()
    with pytest.raises(KeyError, match="Al-Ni"):
        m["Ni-Al"]


def test_plain_labels_name_the_channels():
    m = Monitor(frames=6)
    for a in rattled(L12, 6):
        m.add(a.get_scaled_positions(), np.where(a.numbers == 13, 2, 1), a.cell)
    assert m.map.channels == ["all", "1-1", "1-2", "2-2"]


def test_plot_and_command_line(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    m = run(strained())
    m.map.plot(tmp_path / "a.png", channels="Al-Ni")
    assert len(m.map.plot().axes) == 5
    with pytest.raises(ValueError):
        Map().plot()
    write(tmp_path / "t.extxyz", strained())
    for out in ("b.npz", "b.png"):
        cli.main([str(tmp_path / "t.extxyz"), "--frames", "9", "--map", str(tmp_path / out)])
    assert Map.load(tmp_path / "b.npz").channels[0] == "all"
    assert all((tmp_path / f).stat().st_size > 5000 for f in ("a.png", "b.png"))
