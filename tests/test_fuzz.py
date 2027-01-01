"""Defects found by fuzzing."""
import bz2
import gzip
import lzma
import os
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from test_distance import dist
from test_mutations import B2, FCC, RNG, gas, rattled, run

from braggwater import Laue, Map, Monitor, cli

MELT = [*rattled(FCC, 27), *gas(500, FCC.cell[0, 0], 27)]


def feed(frames, **kw):
    m = Monitor(**{"frames": 9, **kw})
    for s, z, cell in frames:
        m.add(s, z, cell)
    return m


@pytest.mark.parametrize("pack,suffix", [(gzip, "gz"), (lzma, "xz"), (bz2, "bz2")])
def test_cut_compressed_file_is_judged_as_far_as_it_goes(tmp_path, capsys, pack, suffix):
    write(tmp_path / "t.extxyz", MELT)
    data = pack.compress((tmp_path / "t.extxyz").read_bytes())
    f = tmp_path / f"cut.extxyz.{suffix}"
    f.write_bytes(data[:int(.95 * len(data))])
    assert cli.main([str(f), "--frames", "9", "--strict"]) in (1, 2)        # bz2 loses a whole block of 900 kB
    out = capsys.readouterr()
    assert int(out.out.splitlines()[-1].split()[0]) >= 27 and "stopped after" in out.err


@pytest.mark.parametrize("name", ["run@300K.extxyz", "run@300K.extxyz.gz", "run@3.extxyz"])
def test_file_name_with_at_sign(tmp_path, capsys, name):
    write(tmp_path / name, MELT[:18], format="extxyz")
    assert cli.main([str(tmp_path / name), "--frames", "9"]) == 0
    assert "18 frames" in capsys.readouterr().out


def test_ase_index_after_the_file_name(tmp_path, capsys):
    write(tmp_path / "t.extxyz", MELT)
    cli.main([f"{tmp_path / 't.extxyz'}@:18", "--frames", "9"])
    assert "18 frames" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [["--map", "m.txt"], ["--index", "1:x"], ["--index", "::0"]])
def test_bad_options_are_refused_before_the_run(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)
    write("t.extxyz", MELT[:18])
    with pytest.raises(SystemExit) as e:
        cli.main(["t.extxyz", "--frames", "9", *bad])
    assert e.value.code == 2


def test_upper_case_npz(tmp_path):
    write(tmp_path / "t.extxyz", MELT[:18])
    assert cli.main([str(tmp_path / "t.extxyz"), "--frames", "9", "--map", str(tmp_path / "M.NPZ")]) == 0
    assert len(Map.load(tmp_path / "M.NPZ")) == 2


def test_closed_pipe_is_no_damaged_file(tmp_path):
    write(tmp_path / "t.extxyz", MELT)
    r, w = os.pipe()
    os.close(r)
    p = subprocess.run([sys.executable, "-m", "braggwater.cli", str(tmp_path / "t.extxyz"), "--frames", "9"],
                       check=False, stdout=w, stderr=subprocess.PIPE, text=True)
    os.close(w)
    assert "stopped" not in p.stderr and "Traceback" not in p.stderr


def test_fork_needs_slices_in_a_row():
    def ramp(x):
        return np.array([[1, .06 * x, 0], [.06 * x, 1, 0], [0, 0, 1]])
    fr = list(rattled(FCC, 270, u=.05, cell=ramp))
    first = run(fr).forks[0]
    assert (first.frame, first.reported) == (36, 54)
    fr[45:54] = gas(500, FCC.cell[0, 0], 9)
    assert min(f.reported - f.frame for f in run(fr).forks) == 18 == max(f.reported - f.frame for f in run(fr).forks)


@pytest.mark.parametrize("M", [np.diag([-1, 1, 1]), np.eye(3)[[1, 0, 2]], np.diag([-1, -1, -1])])
@pytest.mark.parametrize("at", [9, 13])
def test_relabelled_cell_vectors_are_the_same_crystal(M, at):
    ortho = Atoms("Al6", scaled_positions=RNG(1).random((6, 3)), cell=[3, 3.8, 4.6], pbc=True) * (5, 5, 4)
    fr = [(a.get_scaled_positions(wrap=False), a.numbers, a.cell[:]) for a in rattled(ortho, 36, u=.04, drift=.1)]
    fr[at:] = [(s @ np.linalg.inv(M), z, M @ c) for s, z, c in fr[at:]]
    m = feed(fr)
    assert not m.events and dist(m).max() < .05


def test_cell_reduced_anew_in_every_frame():
    from ase.geometry import minkowski_reduce
    rng, fr = RNG(0), []
    for a in rattled(FCC, 54, u=.05):
        a.set_cell(a.cell[:] @ np.diag(1 + .003 * rng.normal(size=3)), scale_atoms=True)
        cell, op = minkowski_reduce(a.cell[:])
        fr.append((a.get_scaled_positions(wrap=False) @ np.linalg.inv(op), a.numbers, cell))
    m = feed(fr)
    assert not m.events and {r["laue"] for r in m.history} == {"m-3m"}


@pytest.mark.parametrize("turn", [.7, np.pi / 2])
def test_box_that_turns_inside_a_slice(turn):
    c, s = np.cos(turn), np.sin(turn)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    fr = [(a.get_scaled_positions(wrap=False), a.numbers, a.cell[:] @ (R if i >= 5 else np.eye(3)))
          for i, a in enumerate(rattled(FCC, 36))]
    m = feed(fr)
    assert not m.events and {r["laue"] for r in m.history} == {"m-3m"}


def test_many_box_flips_add_up_exactly():
    """Shear in xy and yz to a strain of 9, flipped back as LAMMPS does, against the same run without flips."""
    m = Monitor(frames=9)
    at = FCC
    L = at.cell[0, 0]
    for i, a in enumerate(rattled(at, 300, u=.05)):
        cell = L * np.array([[1, 0, 0], [.03 * i, 1, 0], [0, .03 * i, 1]])
        M = np.eye(3)
        for r, c in ((2, 1), (2, 0), (1, 0)):
            k = np.round((M @ cell)[r, c] / L)
            M[r] -= k * M[c]
        m._unflip(a.get_scaled_positions(wrap=False) @ np.linalg.inv(M), M @ cell, None)
        np.testing.assert_allclose(np.linalg.solve(m.basis, M @ cell), cell, atol=1e-6)


def test_length_unit_does_not_matter():
    fr = [(a.get_scaled_positions(wrap=False), a.numbers, a.cell[:] * 1e-10) for a in MELT]
    assert [e.kinds for e in feed(fr).events] == [("melted",)]


def test_dilute_element_is_not_judged_for_demixing():
    rng, fr = RNG(0), []
    for i in range(54):
        x = rng.random((1000, 3))
        if i >= 27:
            x[:30] *= .4
        fr.append((x, np.array([40] * 30 + [29] * 970), np.eye(3) * 24.))
    assert not feed(fr).events
    assert [e.kinds for e in feed(fr, dilute=.02).events] == [("demixed",)]


@pytest.mark.parametrize("gone", [range(6, 9), range(32, 39)])
def test_element_that_is_away_for_part_of_a_slice(gone):
    few = B2.copy()
    few.numbers[RNG(0).random(len(few)) < .2] = 29
    fr = list(rattled(few, 81, u=.08))
    for i in gone:
        fr[i] = fr[i][fr[i].numbers != 29]
    m = run(fr)
    assert not m.events and dist(m).max() < .1


def test_ids_must_be_unique():
    with pytest.raises(ValueError, match="ids"):
        Monitor().add(FCC.get_scaled_positions(), FCC.numbers, FCC.cell[:], ids=FCC.numbers)


@pytest.mark.parametrize("qmax", [3, 6, 9.9, np.nan])
def test_qmax_must_cover_what_tells_solid_from_liquid(qmax):
    with pytest.raises(ValueError, match="qmax"):
        Monitor(qmax=qmax)


def test_keys_of_a_needle():
    h = np.array([[0, 4096, 0], [1, -4096, 0], [0, 0, 4096], [0, 1, -4096], [-9000, 9000, -9000]])
    assert len(set(Laue._key(h))) == len(h)


def test_rows_of_the_plot_are_centred_on_their_q():
    m = run(rattled(FCC, 18)).map
    mesh = m.plot(channels="all").axes[0].collections[0]
    y = mesh.get_coordinates()[:, 0, 1]
    np.testing.assert_allclose((y[1:] + y[:-1]) / 2, m.q)
