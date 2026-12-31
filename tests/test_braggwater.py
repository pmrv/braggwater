import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from braggwater import Monitor, StructureChanged, amplitudes

RNG = np.random.default_rng


def rattled(atoms, n, u=0.1, seed=0, cell=None, drift=0.0):
    rng = RNG(seed)
    for i in range(n):
        a = atoms.copy()
        if cell is not None:
            a.set_cell(np.asarray(atoms.cell) @ cell(i / n),
                       scale_atoms=True)
        a.positions += rng.normal(0, u, (len(a), 3)) + drift * i
        yield a


def run(frames, **kw):
    m = Monitor(frames=9, **kw)
    for a in frames:
        m.update(a)
    return m


CRYSTALS = {
    "fcc": (bulk("Al", cubic=True) * (5, 5, 5), 48),
    "bcc": (bulk("Fe", cubic=True) * (6, 6, 6), 48),
    "hcp": (bulk("Mg", orthorhombic=True) * (7, 4, 4), 24),
    "hcp-hex": (bulk("Mg") * (7, 7, 4), 24),
    "diamond": (bulk("Si", cubic=True) * (4, 4, 4), 48),
    "B2": (bulk("NiAl", "cesiumchloride", a=2.9) * (7, 7, 7), 48),
    "B1": (bulk("NaCl", "rocksalt", a=5.6, cubic=True) * (4, 4, 4), 48),
    "bct": (Atoms("In2", scaled_positions=[[0, 0, 0], [.5, .5, .5]], cell=[3.25, 3.25, 4.95], pbc=True) * (6, 6, 4), 16),
}


def test_amplitudes_match_direct_sum():
    s, H = RNG(1).random((200, 3)), (9, 7, 5)
    F = amplitudes(s, H)
    h = np.stack(np.meshgrid(np.arange(-9, 10), np.arange(-7, 8), np.arange(6), indexing="ij"), -1)
    D = np.exp(-2j * np.pi * (h @ s.T)).sum(-1)
    assert np.abs(F - D).max() < 0.02 * np.sqrt(200) * 3


@pytest.mark.parametrize("name", CRYSTALS)
def test_laue_group(name):
    at, order = CRYSTALS[name]
    m = run(rattled(at, 9))
    assert m.ref_phase == "crystal" and len(m.laue.ops) == order


@pytest.mark.parametrize("name", CRYSTALS)
def test_silent_under_volume_change_heating_and_drift(name):
    at, _ = CRYSTALS[name]
    u = iter(np.linspace(.05, .2, 90))
    rng = RNG(3)
    m = Monitor(frames=9)
    for i in range(90):
        a = at.copy()
        a.set_cell(np.asarray(at.cell) * (1 + .1 * i / 90), scale_atoms=True)
        a.positions += rng.normal(0, next(u), (len(a), 3)) + .03 * i
        m.update(a)
    assert not m.events


@pytest.mark.parametrize("name", ["fcc", "bcc", "B2"])
@pytest.mark.parametrize("mode", ["tetragonal", "shear"])
def test_reports_symmetry_breaking_strain(name, mode):
    def cell(f):
        e = np.eye(3)
        e[(2, 2) if mode == "tetragonal" else (1, 0)] += .06 * f
        return e
    m = run(rattled(CRYSTALS[name][0], 180, cell=cell))
    assert m.events and "shape" in m.events[0].kinds
    assert .02 < m.events[0].frame / 180 * .06 < .032


def test_hcp_axial_ratio_drift_is_symmetry_conserving():
    m = run(rattled(CRYSTALS["hcp"][0], 90, cell=lambda f: np.diag([1, 1, 1 + .08 * f])))
    assert not m.events and m.history[-1]["shape_sym"] > .06
    m = run(rattled(CRYSTALS["hcp"][0], 90, cell=lambda f: np.diag([1 + .08 * f, 1, 1])))
    assert m.events and "shape" in m.events[0].kinds


def test_bain_path_inside_one_laue_class_is_reported():
    at = bulk("CuAu", "cesiumchloride", a=2.9) * (6, 6, 6)            # L1_0 and B2 share this cell
    at.set_cell(np.asarray(at.cell) @ np.diag([1, 1, 1.35]), scale_atoms=True)
    m = run(rattled(at, 180, cell=lambda f: np.diag([1, 1, 1 - .2 * f])))
    assert m.events and .06 < .2 * m.events[0].frame / 180 < .13 and "shape" in m.events[0].kinds


def test_box_flip_is_ignored():
    at = CRYSTALS["fcc"][0]
    fl = at.copy()
    M = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    fl.set_cell(M @ np.asarray(at.cell), scale_atoms=False)
    assert not run([*rattled(at, 27), *rattled(fl, 27, seed=1)]).events


def test_disordering_needs_element_identity():
    at = CRYSTALS["B2"][0]
    def frames(shuffle):
        rng = RNG(5)
        for i, a in enumerate(rattled(at, 54)):
            if i >= 27 and shuffle:
                a.numbers = rng.permutation(a.numbers)
            yield a
    assert not run(frames(False)).events
    m = run(frames(True))
    assert [e.frame for e in m.events] == [27] and "order" in m.events[0].kinds
    mono = []
    for a in frames(True):
        a.numbers[:] = 13
        mono.append(a)
    assert not run(mono).events


def test_rocksalt_and_zincblende_differ():
    """Identical AA and BB partials: only the cross channel tells them apart."""
    a, b = (bulk("NaCl", s, a=5.6, cubic=True) * (4, 4, 4) for s in ("rocksalt", "zincblende"))
    m = run([*rattled(a, 27), *rattled(b, 27)])
    assert len(m.events) == 1


def test_random_alloy_composition_ramp_is_silent():
    at, rng = CRYSTALS["fcc"][0], RNG(7)
    def frames():
        for i, a in enumerate(rattled(at, 180)):
            a.numbers = np.where(rng.random(len(a)) < .02 + .96 * i / 180, 46, 78)
            yield a
    assert not run(frames()).events


def test_vacancies_and_changing_atom_count_are_silent():
    at, rng = CRYSTALS["fcc"][0], RNG(8)
    def frames():
        for i, a in enumerate(rattled(at, 90)):
            del a[rng.choice(len(a), i // 9, replace=False)]
            yield a
    assert not run(frames()).events


def gas(n, cell, frames, seed=0):
    rng = RNG(seed)
    for _ in range(frames):
        yield Atoms("Al" * n, positions=rng.random((n, 3)) * cell, cell=[cell] * 3, pbc=True)


def test_liquid_glass_crystal():
    at = CRYSTALS["fcc"][0]
    L = at.cell[0, 0]
    frozen = Atoms("Al" * 500, positions=RNG(2).random((500, 3)) * L, cell=[L] * 3, pbc=True)
    m = run([*rattled(at, 27), *gas(500, L, 27), *rattled(frozen, 27), *rattled(at, 27)])
    assert [e.kinds for e in m.events] == [("melted",), ("solidified",), ("crystallized",)]
    assert [e.frame for e in m.events] == [27, 54, 81]


def test_bcc_to_fcc_in_the_same_box():
    b = Atoms("Fe2", scaled_positions=[[0, 0, 0], [.5, .5, .5]], cell=[1, 1, 1], pbc=True) * (6, 6, 6)
    b.set_cell(np.eye(3) * 6 * 2.87, scale_atoms=True)
    f = b.copy()
    k = 2 ** (1 / 6)
    f.set_cell(np.diag([1 / k, 1 / k, k * k]) * 6 * 2.87, scale_atoms=True)
    m = run([*rattled(b, 27), *rattled(f, 27)])
    assert len(m.events) == 1 and "shape" in m.events[0].kinds and len(m.laue.ops) == 48


def test_strict_raises():
    at = CRYSTALS["fcc"][0]
    with pytest.raises(StructureChanged):
        run([*rattled(at, 27), *gas(500, at.cell[0, 0], 27)], strict=True)
