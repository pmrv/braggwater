import numpy as np
import pytest
from ase.build import bulk
from test_mutations import FCC, rattled, run

A = 2 * np.pi * (1 / 4) ** (1 / 3)                               # reduced |q| of fcc (100)


def at(m, q, within=.12):
    return [f for f in m.forks if abs(f.q - q) < within]


def test_shear_forks_each_family_as_geometry_demands():
    def shear(x):
        return np.array([[1, .06 * x, 0], [.06 * x, 1, 0], [0, 0, 1]])
    m = run(rattled(FCC, 270, u=.05, cell=shear))
    q111, q200, q220 = (A * n ** .5 for n in (3, 4, 8))
    assert len(at(m, q111)) == 1 and len(at(m, q111)[0].into) == 2
    assert not at(m, q200)                                       # to first order (200), (020), (002) stay together
    assert at(m, q220)
    assert all(min(np.diff(sorted(f.into))) > .1 and f.frame < f.reported for f in m.forks)
    first = min(m.forks, key=lambda f: f.frame)
    assert first.q > 9 and first.frame < m.events[0].frame       # high orders resolve the strain first
    assert at(m, q111)[0].frame > first.frame


def test_second_fork_of_a_branch():                              # orthorhombic: (200) -> 2 branches -> 3
    def cell(x):
        z, y = min(x, .4) / .4 * .06, max(x - .5, 0) / .5 * .05
        return np.diag([1 - y, 1 + y, 1 + z])
    m = run(rattled(FCC, 360, u=.05, cell=cell))
    a, b = at(m, A * 2, .3)
    assert len(a.into) == len(b.into) == 2 and a.reported <= b.frame


@pytest.mark.parametrize("cell", [lambda x: np.eye(3) * (1 + .1 * x), None,
                                  lambda x: np.eye(3) + .002 * np.random.default_rng(int(1e6 * x)).normal(size=(3, 3))])
def test_expansion_and_box_noise_do_not_fork(cell):
    assert not run(rattled(FCC, 270, cell=cell)).forks


def test_strain_present_from_the_start_is_no_fork():
    still = FCC.copy()
    still.set_cell(np.asarray(FCC.cell) @ np.diag([1, 1, 1.012]), scale_atoms=True)
    assert not run(rattled(still, 90)).forks


def test_forks_end_with_the_crystal():
    from test_mutations import gas
    m = run([*rattled(FCC, 45), *gas(500, 20.25, 45)])
    assert m.families is None and not m.forks


def test_command_line_selects_forks(tmp_path, capsys):
    from ase.io import write

    from braggwater import cli
    f = tmp_path / "t.extxyz"
    write(f, list(rattled(FCC, 60, u=.05, cell=lambda x: np.diag([1, 1, 1 + .06 * x]))))
    assert cli.main([str(f), "--frames", "9", "--notify", "fork", "--strict"]) == 0
    out = capsys.readouterr().out
    assert "forks into" in out and "shape" not in out and "1 events" in out
    assert cli.main([str(f), "--frames", "9", "--strict"]) == 1


def test_superlattice_peaks_do_not_repeat_the_forks():
    l12 = bulk("Ni", cubic=True, a=4.05)
    l12.numbers[0] = 13
    m = run(rattled(l12 * (5, 5, 5), 270, u=.05, cell=lambda x: np.array([[1, .06 * x, 0], [.06 * x, 1, 0], [0, 0, 1]])))
    a = 2 * np.pi * (1 / 4) ** (1 / 3)
    parents = {round((f.q / a) ** 2) for f in m.forks if f.q < a * 9 ** .5}
    assert m.laue is not None and parents == {3, 8}              # not 1, 2, 5, 6


def test_wobbling_box_does_not_fork():
    def cell(x):
        return np.diag([1, 1, 1 + .012 + .02 * np.sin(x * 60 * np.pi)]) if x > .3 else np.eye(3)
    assert not run(rattled(FCC, 270, u=.05, cell=cell)).forks
    assert run(rattled(FCC, 270, u=.05, cell=lambda x: np.diag([1, 1, 1 + .012 * (x > .3)]))).forks
