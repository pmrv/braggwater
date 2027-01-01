"""Each test here fails for at least one deliberate defect that the other tests let pass."""
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from braggwater import Monitor

RNG = np.random.default_rng
FCC = bulk("Al", cubic=True) * (5, 5, 5)
B2 = bulk("NiAl", "cesiumchloride", a=2.9) * (7, 7, 7)


def rattled(atoms, n, u=0.1, seed=0, cell=None, drift=0.0):
    rng = RNG(seed)
    for i in range(n):
        a = atoms.copy()
        if cell is not None:
            a.set_cell(np.asarray(atoms.cell) @ cell(i / n), scale_atoms=True)
        a.positions += rng.normal(0, u, (len(a), 3)) + drift * i
        yield a


def gas(n, cell, frames, seed=0):
    rng = RNG(seed)
    for _ in range(frames):
        yield Atoms("Al" * n, positions=rng.random((n, 3)) * cell, cell=[cell] * 3, pbc=True)


def run(frames, **kw):
    m = Monitor(**{"frames": 9, **kw})
    for a in frames:
        m.update(a)
    return m


def test_drift_is_removed():                                     # M01 M02 M33
    still, moving = run(rattled(FCC, 45)), run(rattled(FCC, 45, drift=.3))
    assert not moving.events
    np.testing.assert_allclose([r["frozen"] for r in moving.history], [r["frozen"] for r in still.history], atol=.02)


def test_hysteresis_and_peak_count_unit():                       # M04 M06
    m = Monitor()
    sl = SimpleNamespace(frozen=.19, frozen_by_element=[.19], conc=[1.0], N=500, peaked=.2,
                         bragg=np.array([[True, True, False]]))
    m.ref, m.ref_phase = object(), "liquid"
    assert m.phase(sl) == "liquid"
    m.ref_phase = "crystal"
    assert m.phase(sl) == "amorphous"                            # two peaks are not a crystal


def test_liquid_option_is_used():                                # M05
    assert run(rattled(FCC, 9, u=.2), liquid=.95).history[0]["phase"] == "liquid"


def test_lost_and_new_options_are_distinct():                    # M29
    fr = [*rattled(B2, 27), *rattled(B2, 27, seed=1)]
    for a in fr[27:]:
        a.numbers = RNG(5).permutation(a.numbers)
    assert run(fr, lost=.99).events == [] and run(fr, new=.99).events


def test_higher_symmetry_is_reported():                          # M10
    t = FCC.copy()
    t.set_cell(np.asarray(FCC.cell) @ np.diag([1, 1, 1.05]), scale_atoms=True)
    m = run([*rattled(t, 27), *rattled(FCC, 27, seed=1)])
    assert len(m.events) == 1 and "symmetry" in m.events[0].kinds


def stack(n):
    from itertools import combinations
    for h in combinations(range(12), n):
        d = np.cumprod([-1 if k in h else 1 for k in range(12)])
        if d[-1] == 1 and d.sum() % 3 == 0:
            break
    site = np.concatenate([[0], np.cumsum(d)[:-1]]) % 3
    a, r3 = 2.55, 3 ** .5
    x = np.array([[u * a, u * a * r3, k * a * (2 / 3) ** .5] for k in range(12) for u in (0, .5)])
    x[:, 1] += np.repeat(site, 2) * a / r3
    return Atoms("Cu24", positions=x, cell=[a, a * r3, 12 * a * (2 / 3) ** .5], pbc=True) * (8, 5, 1)


def test_four_faulted_layers_of_twelve_are_reported():                # M11
    m = run([*rattled(stack(0), 27), *rattled(stack(4), 27, seed=1)])
    assert m.events and m.events[0].before == "crystal m-3m"
    assert "m-3m" not in m.events[0].after


def test_half_molten_cell_is_reported():                         # M14
    at = bulk("Al", cubic=True) * (6, 6, 12)
    fr = list(rattled(at, 54))
    rng = RNG(3)
    for a in fr[27:]:
        s = a.get_scaled_positions()
        m = at.get_scaled_positions()[:, 2] < .5
        s[m] = rng.random((m.sum(), 3)) * [1, 1, .5]
        a.set_scaled_positions(s)
    m = run(fr)
    assert m.events and m.events[0].frame == 27 and m.events[0].details["coherent"] < .6


def test_melting_right_after_a_solid_change_is_its_own_event():  # M17
    other = B2.copy()
    other.numbers[:] = 13
    cell = FCC.cell[0, 0]
    big = bulk("Al", "bcc", a=cell / 6, cubic=True) * (6, 6, 6)
    m = run([*rattled(FCC, 27), *rattled(big, 18, seed=1), *gas(len(big), cell, 27)])
    assert len(m.events) == 2 and m.events[1].kinds == ("melted",) and "melted" not in m.events[0].kinds


def test_single_deviations_do_not_add_up():                      # M19
    L = FCC.cell[0, 0]
    fr = [*rattled(FCC, 27), *gas(500, L, 9), *rattled(FCC, 27, seed=1), *gas(500, L, 9, seed=1), *rattled(FCC, 27, seed=2)]
    assert not run(fr).events


def test_hot_crystal_is_the_same_crystal():                      # M22 Debye-Waller
    for at in (FCC, B2):
        assert not run([*rattled(at, 27, u=.03), *rattled(at, 27, u=.25, seed=1)]).events


def test_liquid_to_crystal_is_named():                           # M23 (README: solidified = liquid to any solid)
    m = run([*gas(500, FCC.cell[0, 0], 27), *rattled(FCC, 27)])
    assert [e.kinds for e in m.events] == [("crystallized",)]


def test_history_volume_is_the_atomic_volume():                  # S06 and the key collision in _judge
    m = run(rattled(FCC, 36))
    np.testing.assert_allclose([r["volume"] for r in m.history], FCC.get_volume() / len(FCC), rtol=1e-6)


def test_history_concentration():                                # S05
    m = run(rattled(B2, 9))
    np.testing.assert_allclose(m.history[0]["conc"], [.5, .5])


def test_volume_change_does_not_move_the_liquid_window():        # S08
    cold = run(rattled(FCC, 9, u=.2)).history[0]["frozen"]
    big = FCC.copy()
    big.set_cell(np.asarray(FCC.cell) * 1.5, scale_atoms=True)
    assert abs(run(rattled(big, 9, u=.3)).history[0]["frozen"] - cold) < .02


def test_noisy_box_is_tolerated():                               # M09 S07 Y04: wobble
    rng = RNG(4)
    fr = []
    for a in rattled(FCC, 90):
        e = rng.normal(0, .012, 3)
        a.set_cell(np.asarray(FCC.cell) @ np.diag(1 + e - e.mean()), scale_atoms=True)
        fr.append(a)
    assert not run(fr).events


def test_ternary_cross_channel_order():                          # M20: order visible only in a cross channel sum
    at = FCC.copy()
    rng = RNG(6)
    z = rng.choice([24, 27, 28], len(at))
    at.numbers = z
    m = run([*rattled(at, 27), *rattled(at, 27, seed=1)])
    assert not m.events and len(m.ref.pairs) == 6


@pytest.mark.parametrize("n", [3, 4])
def test_changing_atom_count_in_ordered_crystal(n):              # M27
    rng = RNG(8)
    fr = []
    for i, a in enumerate(rattled(B2, 54)):
        if i >= 27:
            del a[rng.choice(len(a), len(a) // n, replace=False)]
        fr.append(a)
    m = run(fr)
    assert not m.events


def test_laue_group_uses_intensities():                          # Y02: L1_0 order in a metrically cubic cell
    at = bulk("Cu", cubic=True, a=3.9) * (5, 5, 5)
    at.numbers[np.isclose(at.get_scaled_positions()[:, 2] * 10 % 2, 1)] = 79
    m = run(rattled(at, 9))
    assert m.laue.name == "4/mmm"


def test_index_option(tmp_path):                                 # C01
    from ase.io import write

    from braggwater import cli
    f = tmp_path / "t.extxyz"
    write(f, [*rattled(FCC, 27), *gas(500, FCC.cell[0, 0], 27)])
    assert cli.main([str(f), "--frames", "9", "--index", ":27", "--strict"]) == 0


def test_drift_is_followed_by_id_while_atoms_come_and_go():
    rng, m = RNG(9), Monitor(frames=9)
    for a in rattled(B2, 54, drift=.3):
        keep = np.sort(rng.permutation(len(a))[:-rng.integers(1, 9)])
        m.add(a.get_scaled_positions(wrap=False)[keep], a.numbers[keep], np.array(a.cell), ids=keep)
    assert not m.events and min(r["frozen"] for r in m.history) > .7


@pytest.mark.parametrize("n0", [4, 15, 25, 33, 60])
def test_composition_ramp_is_silent_from_any_start(n0):
    at, rng, m = bulk("Pd", cubic=True) * (4, 4, 4), RNG(n0), Monitor(frames=9)
    order = rng.permutation(256)
    for i, a in enumerate(rattled(at, 120)):
        a.numbers[order[:min(n0 + 2 * i, 250)]] = 78
        m.update(a)
    assert not m.events


def test_random_loading_of_interstitial_sites_is_silent_and_ordering_is_not():
    host, rng = bulk("Pd", cubic=True) * (5, 5, 5), RNG(2)
    a0 = host.cell[0, 0] / 5
    sites = host.positions + [a0 / 2, 0, 0]
    order = rng.permutation(500)

    def frames(pick, n, seed):
        for k in range(n):
            idx = pick(k)
            yield from rattled(host + Atoms("H" * len(idx), positions=sites[idx]), 1, seed=seed + k)
    ramp = run(frames(lambda k: order[:5 * k + 5], 99, 0))
    assert not ramp.events
    layer = np.flatnonzero(np.round(sites[:, 2] / a0 * 2).astype(int) % 2 == 0)
    m = run([*frames(lambda k: order[:250], 27, 0), *frames(lambda k: layer, 27, 99)])
    assert m.events and "order" in m.events[0].kinds


def test_glass_and_liquid_demixing():
    rng = RNG(1)
    L = 22.0
    x = rng.random((600, 3)) * L
    mixed = Atoms(["Cu", "Zr"] * 300, positions=x, cell=[L] * 3, pbc=True)
    slabs = Atoms(np.where(x[:, 2] < L / 2, "Cu", "Zr"), positions=x, cell=[L] * 3, pbc=True)
    m = run([*rattled(mixed, 27), *rattled(slabs, 27, seed=1)])
    assert m.history[0]["phase"] == "amorphous" and [e.kinds for e in m.events] == [("demixed",)]

    def liquid(split, frames):
        for _ in range(frames):
            y = rng.random((600, 3)) * L
            if split:
                y[:, 2] = y[:, 2] / 2 + np.arange(600) % 2 * L / 2
            yield Atoms(["Cu", "Zr"] * 300, positions=y, cell=[L] * 3, pbc=True)
    m = run([*liquid(False, 27), *liquid(True, 27)])
    assert m.events and "demixed" in m.events[0].kinds


def test_strained_glass():
    x = RNG(1).random((600, 3)) * 22
    glass = Atoms("Cu600", positions=x, cell=[22] * 3, pbc=True)
    m = run([*rattled(glass, 27), *rattled(glass, 27, seed=1, cell=lambda f: np.diag([1, 1, 1.2]))])
    assert [e.kinds for e in m.events] == [("shape",)]


def test_weak_superstructure():
    at = bulk("Po", "sc", a=3.0) * (12, 12, 12)
    dimer = at.copy()
    dimer.positions[:, 2] += .05 * 3.0 * np.where(np.round(at.positions[:, 2] / 3) % 2, 1, -1)
    m = run([*rattled(at, 27), *rattled(dimer, 27, seed=1)])
    assert m.events and "order" in m.events[0].kinds


def test_diffuse_scattering_beside_peaks_is_not_a_superstructure():
    at = bulk("Fe", cubic=True) * (10, 10, 10)
    wave = at.copy()                                             # long-wave strain field, as around a defect
    wave.positions += .12 * np.sin(2 * np.pi * at.get_scaled_positions())
    m = run([*rattled(at, 27), *rattled(wave, 27, seed=1)])
    assert not m.events
    assert not Monitor._beside(np.array([[5, 0, 0]]), np.array([[3, 0, 0]]))[0]
    assert Monitor._beside(np.array([[-4, 1, 0]]), np.array([[3, 0, 0]]))[0]


def polycrystal(grains, size, cells):
    from scipy.spatial.transform import Rotation
    rng, L = RNG(4), size
    seeds, grid = rng.random((grains, 3)) * L, bulk("Al", cubic=True) * (cells, cells, cells)
    pts = []
    for k, c in enumerate(seeds):
        p = (grid.positions - grid.positions.mean(0)) @ Rotation.random(rng=rng).as_matrix() + c
        p = p[((p >= 0) & (p < L)).all(1)]
        d = p[:, None] - seeds
        pts.append(p[np.linalg.norm(d - L * np.round(d / L), axis=2).argmin(1) == k])
    p = np.concatenate(pts)
    return Atoms(f"Al{len(p)}", positions=p, cell=[L] * 3, pbc=True)


@pytest.mark.parametrize("grains, size, cells", [(6, 46.0, 22), (14, 60.0, 28)])      # the second has no peak of its own
def test_coarse_polycrystal_is_a_crystal(grains, size, cells):
    m = run(rattled(polycrystal(grains, size, cells), 9))
    assert m.history[0]["phase"] == "crystal"


@pytest.mark.parametrize("frozen,phase", [(.3, "amorphous"), (.5, "crystal")])
def test_slow_liquid_without_peaks_is_no_crystal(frozen, phase):
    sl = SimpleNamespace(frozen=frozen, frozen_by_element=[frozen], conc=[1.0], N=54, peaked=.5,
                         bragg=np.zeros((1, 9), bool))
    assert Monitor().phase(sl) == phase


def test_singular_deformation_is_infinite_strain():
    from braggwater.symmetry import spread
    assert spread(np.diag([1, 1, 0])) == np.inf and spread(np.eye(3) * 2) == 0
    for seed in range(40):                                       # rounding makes the zero eigenvalue negative in some
        a, b = RNG(seed).normal(size=(2, 3))
        assert spread(np.array([a, b, a + b])) == np.inf


def test_solid_minority_in_a_liquid_is_not_a_liquid():
    host = bulk("W", cubic=True) * (4, 4, 4)
    n, L, rng = 1200, host.cell[0, 0], RNG(3)
    m = run(a + Atoms(f"Li{n}", positions=rng.random((n, 3)) * L) for a in rattled(host, 9))
    assert m.history[0]["frozen"] < .15 and m.history[0]["phase"] == "crystal"


def test_elements_may_soften_differently():
    rng, light = RNG(6), B2.numbers == 13

    def frames():
        for i in range(90):
            a = B2.copy()
            a.positions += rng.normal(0, 1, (len(a), 3)) * np.where(light, .06 + .32 * i / 90, .06)[:, None]
            yield a
    assert not run(frames()).events


ONLY = dict(shape=.15, stretch=9, lost=9, new=9, weak=10 ** 9, asym=9, coherent=-1)            # every check off


def only(name):
    """Options that leave a single check on, at its default."""
    return {k: v for k, v in ONLY.items() if k != name}


def test_shape_noise_widens_the_limit_but_only_so_far():
    def saw(top):
        return run([*rattled(FCC, 27), *rattled(FCC, 45, seed=1, cell=lambda f: np.diag([1, 1, 1 + top * (f * 5 % 1)]))])
    assert not saw(.07).events and saw(.14).events


def random_alloy(n=27, seed=0):
    at = FCC.copy()
    at.numbers = RNG(6).permutation(np.repeat([28, 78], 250))
    return list(rattled(at, n, seed=seed))


def layered(n=27, seed=1):
    at = FCC.copy()
    at.numbers = np.where(np.isclose(FCC.get_scaled_positions()[:, 2] * 10 % 2, 1), 78, 28)
    return list(rattled(at, n, seed=seed))


@pytest.mark.parametrize("check, kind", [("new", "order"), ("weak", "order"), ("coherent", None)])
def test_each_check_sees_ordering_alone(check, kind):            # the total density does not change here
    fr = [*random_alloy(), *layered()]
    m = run(fr, **only(check))
    assert [e.kinds for e in m.events] == ([(kind,)] if kind else [])
    assert not run(fr, **ONLY).events


def test_coherence_alone_sees_melting_of_a_part():
    at = bulk("Al", cubic=True) * (6, 6, 12)
    fr, rng = list(rattled(at, 54)), RNG(3)
    for a in fr[27:]:
        s = a.get_scaled_positions()
        m = at.get_scaled_positions()[:, 2] < .5
        s[m] = rng.random((m.sum(), 3)) * [1, 1, .5]
        a.set_scaled_positions(s)
    assert run(fr, **only("coherent")).events and not run(fr, **ONLY).events


def test_new_element_in_ordered_interstitial_sites_is_reported():
    host = bulk("Pd", cubic=True) * (5, 5, 5)
    a0 = host.cell[0, 0] / 5
    sites = host.positions + [a0 / 2, 0, 0]
    layer = sites[np.round(sites[:, 2] / a0 * 2).astype(int) % 2 == 0]
    m = run([*rattled(host, 27), *rattled(host + Atoms(f"H{len(layer)}", positions=layer), 27, seed=1)])
    assert m.events and "order" in m.events[0].kinds


def test_hopping_atoms_do_not_bias_the_drift():
    rng, cell = RNG(2), np.eye(3) * 20.0
    d = np.full((500, 3), .01) + rng.normal(0, .002, (500, 3))
    d[:150] = rng.random((150, 3)) * [.5, .5, .5]
    np.testing.assert_allclose(Monitor._drift(d, cell), .01, atol=.002)


def test_qmax_sets_the_range_and_not_the_verdict():
    fr = list(rattled(FCC, 9, u=.2))
    a, b = run(fr, qmax=11), run(fr)
    assert len(a.hkl) < .5 * len(b.hkl) and a.history[0]["frozen"] == pytest.approx(b.history[0]["frozen"], abs=1e-3)


def test_splitting_an_element_in_two_changes_no_total():
    one = FCC.copy()
    two = random_alloy(1)[0]
    a, b, c = Monitor(frames=9), Monitor(frames=9), Monitor(frames=9)
    for x in rattled(one, 9, u=.25):
        s, cell = x.get_scaled_positions(wrap=False), np.array(x.cell)
        a.add(s, one.numbers, cell)
        b.add(s, two.numbers, cell)
        c.add(s, 200 - two.numbers, cell)                       # elements sorted the other way round
    np.testing.assert_allclose(a.ref.TNN, b.ref.TNN, atol=1e-3)
    np.testing.assert_allclose(a.ref.ENN, b.ref.ENN, atol=1e-3)
    k = b.ref.channel[28, 78], c.ref.channel[122, 172]
    np.testing.assert_allclose(b.ref.E[k[0]], c.ref.E[k[1]], atol=1e-3)


def test_peaks_need_a_share_of_the_atoms():
    from braggwater.slices import Slice
    assert list(Slice._peaks(np.array([30.0, 170.0]), 4000)) == [False, True]
    assert list(Slice._peaks(np.array([10.0, 21.0]), 100)) == [False, True]


def test_noise_in_the_reference_is_not_a_gain_of_symmetry():
    t = FCC.copy()
    t.set_cell(np.asarray(FCC.cell) @ np.diag([1, 1, 1.009]), scale_atoms=True)       # just beyond the tolerance
    m = run([*rattled(t, 9), *rattled(FCC, 36, seed=1)])
    assert m.laue.name == "4/mmm" and not m.events


def test_random_alloy_with_slow_or_fast_swaps_is_silent():
    for every in (1, 6, 30):
        at, rng, m = random_alloy(1)[0], RNG(every), Monitor(frames=9)
        for i, a in enumerate(rattled(at, 90)):
            a.numbers = at.numbers
            m.update(a)
            if i % every == 0:
                at.numbers = rng.permutation(at.numbers)
        assert not m.events


CELLS = {"111": ([[1, -1, 0], [1, 1, -2], [1, 1, 1]], (7, 4, 4)), "110": ([[1, -1, 0], [0, 0, 1], [1, 1, 0]], (6, 8, 6)),
         "210": ([[2, 1, 0], [-1, 2, 0], [0, 0, 1]], (4, 4, 7)), "112": ([[1, 1, -1], [1, -1, 0], [1, 1, 2]], (5, 7, 3))}


@pytest.mark.parametrize("structure", ["fcc", "bcc"])
@pytest.mark.parametrize("cell", CELLS)
def test_orientation_of_the_supercell_does_not_matter(cell, structure):
    from ase.build import make_supercell
    P, n = CELLS[cell]
    at = make_supercell(bulk("Cu", structure, a=3.6 if structure == "fcc" else 2.9, cubic=True), P) * n
    m = run(rattled(at, 9))
    assert m.laue.name == "m-3m" and len(m.laue.ops) == 48
    m = run([*rattled(at, 27), *rattled(at, 27, seed=1, cell=lambda f: np.diag([1, 1, 1.04]))])
    assert m.events and "shape" in m.events[0].kinds


def test_polar_displacement_is_seen_by_intensities_alone():
    b2 = B2.copy()
    b2.positions[b2.numbers == 13, 2] += .4                        # cell and set of peaks stay the same
    m = run([*rattled(B2, 27), *rattled(b2, 27, seed=1)], **only("asym"))
    assert [e.kinds for e in m.events] == [("symmetry",)]


def test_frame_from_lammps_keeps_tilt_and_types():
    import ctypes

    from braggwater.lammps import frame
    cell = np.array([[10., 0, 0], [1, 11, 0], [2, 3, 12]])
    lo, s = np.array([-1., 2, .5]), RNG(0).random((20, 3))
    types = [1, 2] * 10

    class Lammps:
        def get_natoms(self):
            return 20

        def gather_atoms(self, name, kind, count):
            if name == "x":
                return (ctypes.c_double * 60)(*(s @ cell + lo).ravel())
            return (ctypes.c_int * 20)(*types)

        def extract_box(self):
            return list(lo), list(lo + np.diag(cell)), 1.0, 3.0, 2.0, [1, 1, 1], 0        # xy, yz, xz

    x, z, h = frame(Lammps())
    np.testing.assert_allclose(x, s, atol=1e-9)
    np.testing.assert_allclose(h, cell)
    assert list(z) == types


def test_frames_option_of_the_command_line(tmp_path, capsys):
    from ase.io import write

    from braggwater import cli
    f = tmp_path / "t.extxyz"
    write(f, list(rattled(FCC, 24)))
    assert cli.main([str(f), "--frames", "8"]) == 0
    assert "24 frames, 3 slices, 0 events" in capsys.readouterr().out
