"""Invariances, bad input, command line, live use."""
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import bulk
from ase.io import write
from test_braggwater import CRYSTALS, gas, rattled, run

from braggwater import KINDS, Monitor, Slice, cli

RNG = np.random.default_rng


def switch(at, seed=0):
    """27 crystal frames, then 27 liquid-like ones."""
    return [*rattled(at, 27, seed=seed), *gas(len(at), at.cell[0, 0], 27, seed=seed)]


def test_result_does_not_depend_on_rigid_rotation_or_origin():
    at = CRYSTALS["fcc"][0]
    fr = switch(at)
    ref = run(fr)
    Q = np.linalg.qr(RNG(0).normal(size=(3, 3)))[0]
    turned = []
    for a in fr:
        b = a.copy()
        b.positions += [1.3, .4, 2.2]
        b.set_cell(np.asarray(a.cell) @ Q, scale_atoms=False)
        b.positions = b.positions @ Q
        turned.append(b)
    m = run(turned)
    assert [(e.frame, e.kinds) for e in m.events] == [(e.frame, e.kinds) for e in ref.events]
    np.testing.assert_allclose([r["frozen"] for r in m.history], [r["frozen"] for r in ref.history], atol=.02)


def test_wrapping_does_not_matter():
    at = CRYSTALS["bcc"][0]
    a, b = list(rattled(at, 45, drift=.05)), []
    for x in a:
        y = x.copy()
        y.wrap()
        b.append(y)
    ma, mb = run(a), run(b)
    assert not ma.events and not mb.events
    np.testing.assert_allclose([r["frozen"] for r in ma.history], [r["frozen"] for r in mb.history], atol=1e-3)


@pytest.mark.parametrize("reps", [(4, 5, 7), (3, 6, 9)])
def test_laue_group_of_the_crystal_not_of_the_box(reps):
    m = run(rattled(bulk("Al", cubic=True) * reps, 9))
    assert m.laue.name == "m-3m"


def test_primitive_and_cubic_cells_agree():
    m = run(rattled(bulk("Al") * (8, 8, 8), 9))
    assert m.laue.name == "m-3m"


def test_substitution_keeps_the_structure():
    at = CRYSTALS["B1"][0]
    other = at.copy()
    other.numbers[at.numbers == 11] = 19                     # Na -> K on the same sites
    assert not run([*rattled(at, 27), *rattled(other, 27)]).events


@pytest.mark.parametrize("new", [13, 40])                    # sorts before and after the host
def test_element_that_appears_later_is_checked_for_order(new):
    at = CRYSTALS["fcc"][0].copy()
    at.numbers[:] = 29
    corner = np.isclose(at.get_scaled_positions() * 5 % 1, 0, atol=1e-6) | np.isclose(at.get_scaled_positions() * 5 % 1, 1)
    order, rand = at.copy(), at.copy()
    order.numbers[corner.all(1)] = new                       # L1_2
    rand.numbers[RNG(0).choice(len(at), len(at) // 4, replace=False)] = new
    assert not run([*rattled(at, 27), *rattled(rand, 27)]).events
    m = run([*rattled(at, 27), *rattled(order, 27)])
    assert [e.frame for e in m.events] == [27] and "order" in m.events[0].kinds


def test_ternary_channels():
    at = CRYSTALS["fcc"][0].copy()
    at.numbers = RNG(0).choice([24, 27, 28], len(at))
    m = run(rattled(at, 27))
    assert len(m.ref.pairs) == 6 and not m.events


def test_transient_shorter_than_confirm_is_ignored():
    at = CRYSTALS["fcc"][0]
    fr = [*rattled(at, 27), *gas(500, at.cell[0, 0], 9), *rattled(at, 27)]
    assert not run(fr).events
    assert run(fr, confirm=1).events


def test_changes_that_go_on_are_one_event():
    at = CRYSTALS["fcc"][0]
    m = run([*rattled(at, 27), *(x for k in range(1, 5) for x in rattled(at, 18, seed=k,
                                 cell=lambda f, k=k: np.diag([1, 1, 1.12 ** k])))])
    assert len(m.events) == 1 and m.events[0].settled > m.events[0].reported and m.events[0].frame == 27


def test_partial_slice_reports_nothing():
    m = run(list(rattled(CRYSTALS["fcc"][0], 8)))
    assert not m.history and isinstance(m.slice, Slice)


@pytest.mark.parametrize("bad", ["shape", "types", "nan", "flat", "empty"])
def test_bad_frames_are_refused(bad):
    s, z, c = RNG(0).random((20, 3)), np.ones(20, int), np.eye(3) * 8.
    if bad == "shape":
        s = s[:, :2]
    elif bad == "types":
        z = z[:-1]
    elif bad == "nan":
        s[3, 1] = np.nan
    elif bad == "flat":
        c[2] = c[1]
    else:
        s, z = s[:0], z[:0]
    with pytest.raises(ValueError):
        Monitor().add(s, z, c)


@pytest.mark.parametrize("kw", [dict(frames=2), dict(confirm=0)])
def test_bad_options_are_refused(kw):
    with pytest.raises(ValueError):
        Monitor(**kw)


def test_command_line(tmp_path, capsys):
    f = tmp_path / "t.extxyz"
    write(f, switch(CRYSTALS["fcc"][0]))
    assert cli.main([str(f), "--frames", "9"]) == 0
    assert "melted" in capsys.readouterr().out
    assert cli.main([str(f), "--frames", "9", "--strict"]) == 1
    r = subprocess.run([sys.executable, "-m", "braggwater.cli", "--help"], check=False, capture_output=True, text=True)
    assert r.returncode == 0 and "--strict" in r.stdout


def test_attached_to_ase_dynamics():
    from ase.calculators.emt import EMT
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    a = bulk("Cu", cubic=True) * (3, 3, 3)
    a.calc = EMT()
    MaxwellBoltzmannDistribution(a, temperature_K=600, rng=RNG(0))
    m = Monitor(frames=10)
    dyn = Langevin(a, 5 * units.fs, temperature_K=300, friction=.02, rng=RNG(1))
    dyn.attach(lambda: m.update(a), interval=5)
    dyn.run(200)
    assert len(m.history) == 4 and not m.events and m.laue.name == "m-3m"


def test_live_lammps():
    lammps = pytest.importorskip("lammps")
    from braggwater.lammps import run as watch
    L = lammps.lammps(cmdargs=["-screen", "none", "-log", "none", "-nocite"])
    L.commands_string("""units lj
atom_modify map array
lattice fcc 0.95
region b block 0 6 0 6 0 6
create_box 1 b
create_atoms 1 box
mass 1 1
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
velocity all create 0.4 1
fix 1 all nvt temp 0.2 3.0 0.5""")
    ev = watch(L, 6000, Monitor(frames=12), every=25)
    assert [e.kinds for e in ev] == [("melted",)]


def test_random_gas_never_looks_solid():
    for seed in range(5):
        m = run(gas(200, 12., 45, seed=seed))
        assert {r["phase"] for r in m.history} == {"liquid"}


def test_element_labels_may_be_strings():
    at = CRYSTALS["B2"][0]
    m = Monitor(frames=9)
    for a in rattled(at, 18):
        m.add(a.get_scaled_positions(), np.array(a.get_chemical_symbols()), np.asarray(a.cell))
    assert list(m.species) == ["Al", "Ni"] and not m.events


def test_one_atom_crystal_cell_does_not_crash():
    m = Monitor(frames=9)
    for _ in range(18):
        m.update(Atoms("Fe", cell=[2.8] * 3, pbc=True))
    assert len(m.history) == 2


def test_growing_atom_count_does_not_blind_the_monitor():
    at = bulk("Al", cubic=True) * (6, 6, 6)
    L = at.cell[0, 0]
    m = run([*gas(60, L, 27), *rattled(at, 27)])
    assert [e.kinds for e in m.events] == [("crystallized",)] and m.events[0].after == "crystal m-3m"


def test_regridding_keeps_the_reference():
    at = CRYSTALS["B2"][0]
    rng = RNG(3)
    few = at[rng.permutation(len(at))[: len(at) // 2]]           # half the sites empty at random
    m = run([*rattled(few, 27), *rattled(at, 27)])
    assert not m.events and m.ref.start == 0


def test_close_reports_what_ran_out_of_frames():
    at = CRYSTALS["fcc"][0]
    m = run([*rattled(at, 27), *gas(500, at.cell[0, 0], 17)])
    assert not m.events
    ev = m.close()
    assert [(e.kinds, e.frame, e.confirmed) for e in ev] == [(("melted",), 27, False)] and not m.close()


def test_reused_buffers():
    at = CRYSTALS["fcc"][0]
    a, b, buf = Monitor(frames=9), Monitor(frames=9), np.empty((len(at), 3))
    for x in rattled(at, 45, drift=.05):
        s = x.get_scaled_positions(wrap=False)
        buf[:] = s
        a.add(s, x.numbers, np.array(x.cell))
        b.add(buf, x.numbers, np.array(x.cell))
    assert [r["frozen"] for r in a.history] == [r["frozen"] for r in b.history]


@pytest.mark.parametrize("drift", [.6, 1.2])
def test_fast_drift(drift):
    m = run(rattled(CRYSTALS["fcc"][0], 27, drift=drift))
    assert {r["phase"] for r in m.history} == {"crystal"} and m.history[-1]["frozen"] > .7


def test_second_change_inside_a_transformation_is_told():
    at, rng = CRYSTALS["B2"][0], RNG(5)
    heard = []
    m = Monitor(frames=9, on_event=heard.append, notify=KINDS[:-1])
    fr = [*rattled(at, 27), *rattled(at, 45, seed=1, cell=lambda f: np.diag([1, 1, 1.05]))]
    out = []
    for i, a in enumerate(fr):
        if i >= 45:
            a.numbers = rng.permutation(a.numbers)
        out += m.update(a)
    assert out == heard and len(m.events) == 1 and len(out) == 2
    assert out[0].kinds == ("shape",) and "order" in out[1].kinds and out[1].frame == out[0].frame


def test_command_line_says_when_nothing_was_compared(tmp_path):
    f = tmp_path / "t.extxyz"
    write(f, list(rattled(CRYSTALS["fcc"][0], 9)))
    assert cli.main([str(f)]) == 2


def test_volume_in_history_is_per_atom_throughout():
    m = run(rattled(CRYSTALS["fcc"][0], 27))
    v = [r["volume"] for r in m.history]
    np.testing.assert_allclose(v, CRYSTALS["fcc"][0].get_volume() / 500)
