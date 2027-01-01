"""Defects found in review, and promises that no other test kept."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write
from test_distance import dist, shear
from test_mutations import FCC, RNG, gas, polycrystal, rattled, run

from braggwater import Monitor, cli


def exchange(at, new, share):
    """``at`` in which ``share(i)`` of the atoms has become element ``new`` in frame i."""
    turn = RNG(1).random(len(at))
    out = list(rattled(at, 54))
    for i, a in enumerate(out):
        a.numbers[turn < share(i)] = new
    return out


@pytest.mark.parametrize("cells,n", [(5, 1), (6, 1), (6, 12), (9, 25)])
def test_dilute_hopping_interstitials_do_not_change_the_host(cells, n):
    fe = bulk("Fe", cubic=True) * (cells, cells, cells)
    a, rng = fe.cell[0, 0] / cells, RNG(2)
    fr = []
    for i, x in enumerate(rattled(fe, 90)):
        if i % 18 == 0:                                          # octahedral sites, all along one axis at a time
            site = (rng.integers(0, cells, (n, 3)) + rng.permutation([.5, .5, 0])) * a
        fr.append(x + Atoms(f"C{n}", positions=site))
    m = run(fr)
    assert m.laue.name == "m-3m" and not m.events and dist(m).max() < .03
    assert n > 1 or run(fr, dilute=0).events


def test_order_that_grows_from_a_dilute_alloy_is_reported():
    at = bulk("Cu", cubic=True) * (8, 8, 8)
    rng, few, rand, order = RNG(4), at.copy(), at.copy(), at.copy()
    few.numbers[rng.choice(len(at), len(at) // 25, replace=False)] = 79
    rand.numbers[rng.choice(len(at), len(at) // 4, replace=False)] = 79
    order.numbers[::4] = 79                                      # L1_2
    assert not run([*rattled(few, 27), *rattled(rand, 27)]).events
    m = run([*rattled(few, 27), *rattled(order, 27)])
    assert [e.frame for e in m.events] == [27] and "order" in m.events[0].kinds


@pytest.mark.parametrize("share", [lambda i: i / 12, lambda i: i / 100])
def test_element_that_comes_up_inside_the_first_slice(share):
    m = run(exchange(FCC, 78, share))
    np.testing.assert_allclose([r["volume"] for r in m.history], FCC.get_volume() / len(FCC))
    assert not m.events and dist(m).max() < .03
    assert "Pt" in m.map.channels[-1]


def test_vacancies_do_not_count_as_shift():
    gone = RNG(0).random(len(FCC))
    fr = [a[gone > .3 * i / 90] for i, a in enumerate(rattled(FCC, 90))]
    m = run(fr)
    assert not m.events and dist(m).max() < .05


def test_noise_of_an_oblique_cell_is_no_flip():
    M = np.array([[1, 0, 0], [3, 1, 0], [2, -3, 1]])
    rng, m = RNG(0), Monitor(frames=9)
    for a in rattled(FCC, 90):
        cell = np.asarray(a.cell) @ (np.eye(3) + .008 * rng.normal(size=(3, 3)))
        m.add(a.get_scaled_positions(wrap=False) @ np.linalg.inv(M), a.numbers, M @ cell)
    assert not m.events and not m.forks


@pytest.mark.parametrize("seed", range(4))
def test_chance_in_a_small_mixture_is_no_demixing(seed):
    rng, n = RNG(seed), 400
    at = Atoms(np.where(np.arange(n) < n / 2, "Cu", "Zr"), positions=rng.random((n, 3)) * 18.5, cell=[18.5] * 3, pbc=True)
    fr = []
    for i, a in enumerate(rattled(at, 180)):                     # a glass in which atoms swap places
        if i % 18 == 0:
            z = rng.permutation(at.numbers)
        a.numbers = z
        fr.append(a)
    m = run(fr)
    assert {r["phase"] for r in m.history} == {"amorphous"} and not m.events


def test_glass_that_mixes_is_reported():
    x = RNG(1).random((600, 3)) * 22
    slabs, mixed = (Atoms(np.where(m, "Cu", "Zr"), positions=x, cell=[22] * 3, pbc=True)
                    for m in (x[:, 2] < 11, np.arange(600) % 2 == 0))
    m = run([*rattled(slabs, 27), *rattled(mixed, 27, seed=1)])
    assert [e.kinds for e in m.events] == [("mixed",)]


def test_distance_counts_the_part_that_melted():
    fr, rng = list(rattled(FCC, 54)), RNG(3)
    for a in fr[27:]:
        a.positions[::2] = rng.random((250, 3)) * FCC.cell[0, 0]
    d = dist(run(fr))
    assert d[:3].max() < .02 and d[3:5].min() > .4               # half the amplitude, the same peaks


def test_a_few_fixed_atoms_do_not_make_a_liquid_solid():
    fr = list(gas(500, FCC.cell[0, 0], 9))
    for a in fr:
        a.numbers[:10], a.positions[:10] = 74, FCC.positions[:10]
    m = run(fr)
    assert m.history[0]["frozen_by_element"][1] > .9 and m.history[0]["phase"] == "liquid"


def test_steady_shear_forks_each_family_once():
    m = run(rattled(FCC, 270, u=.05, cell=shear))
    assert m.events and len(m.forks) == 4                        # (333), (220), (111), part of (422) after the event
    assert all(f.reported - f.frame == 18 for f in m.forks)      # dated by the first of two slices


@pytest.mark.parametrize("n", [100, 600])
def test_ids_must_match_the_atoms(n):
    with pytest.raises(ValueError, match="ids"):
        Monitor().add(FCC.get_scaled_positions(), FCC.numbers, np.asarray(FCC.cell), ids=np.arange(n))


def test_strict_counts_a_change_that_ran_out_of_frames(tmp_path, capsys):
    write(tmp_path / "t.extxyz", [*rattled(FCC, 27), *gas(500, FCC.cell[0, 0], 17)])
    assert cli.main([str(tmp_path / "t.extxyz"), "--frames", "9", "--strict"]) == 1
    assert "(unconfirmed)" in capsys.readouterr().out


def test_single_crystal_after_a_polycrystal_without_peaks_is_reported():
    grains = polycrystal(6, 46.0, 22)
    single = bulk("Al", a=46 / 11, cubic=True) * (11, 11, 11)
    start = run(rattled(grains, 9, u=.2))
    assert not start.ref.bragg.any()
    m = run([*rattled(grains, 9, u=.2), *rattled(single, 27, u=.2, seed=1)])
    assert m.history[0]["phase"] == "crystal" and m.history[0]["laue"] == "-1"
    assert len(m.events) == 1 and m.events[0].frame == 9 and "symmetry" in m.events[0].kinds
    assert m.laue.name == "m-3m"                                 # the slice without peaks is no longer the reference


@pytest.mark.parametrize("melts,status", [(False, 2), (True, 1)])
def test_damaged_file_is_judged_as_far_as_it_goes(tmp_path, capsys, melts, status):
    f, png = tmp_path / "t.traj", tmp_path / "m.npz"
    write(f, [*rattled(FCC, 27), *(gas(500, FCC.cell[0, 0], 27) if melts else rattled(FCC, 27))])
    f.write_bytes(f.read_bytes()[:-3000])
    assert cli.main([str(f), "--frames", "9", "--strict", "--map", str(png)]) == status
    out = capsys.readouterr()
    assert "slices" in out.out and "stopped after" in out.err and png.exists()


def test_missing_file_and_bad_options_are_not_a_change(tmp_path):
    assert cli.main([str(tmp_path / "none.traj"), "--strict"]) == 2
    for bad in (["--frames", "3"], ["--map", str(tmp_path / "no" / "m.png")]):
        with pytest.raises(SystemExit) as e:
            cli.main(["t.traj", *bad])
        assert e.value.code == 2


def test_lammps_obeys_what_a_callback_changed():
    lammps = pytest.importorskip("lammps")
    from braggwater.lammps import run as watch
    L = lammps.lammps(cmdargs=["-screen", "none", "-log", "none", "-nocite"])
    L.commands_string("""units lj
atom_modify map array
lattice fcc 0.95
region b block 0 5 0 5 0 5
create_box 1 b
create_atoms 1 box
mass 1 1
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
velocity all create 0.4 1
fix 1 all nvt temp 0.2 3.0 0.5""")
    with pytest.raises(ValueError, match="every"):
        watch(L, 100, Monitor(), every=0)

    def cool(event):
        L.commands_string("unfix 1\nfix 1 all nvt temp 0.5 0.5 0.1")
    ev = watch(L, 8000, Monitor(frames=12, notify="melted", on_event=cool), every=25)
    assert [e.kinds for e in ev] == [("melted",)]
    assert L.get_thermo("temp") < 1
