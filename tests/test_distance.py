import numpy as np
import pytest
from ase.build import bulk
from test_mutations import B2, FCC, RNG, gas, rattled, run


def dist(m):
    return np.array([r["distance"] for r in m.history])


def shear(x):
    return np.array([[1, .06 * x, 0], [.06 * x, 1, 0], [0, 0, 1]])


@pytest.mark.parametrize("at", [FCC, B2, bulk("Mg", orthorhombic=True) * (7, 4, 4)])
def test_stays_near_zero_under_heating_and_expansion(at):
    u = iter(np.linspace(.05, .22, 90))
    frames = [next(rattled(at, 1, u=next(u), seed=i, cell=lambda _, i=i: np.eye(3) * (1 + .03 * i / 90))) for i in range(90)]
    d = dist(run(frames))
    assert d[0] < 1e-6 and d.max() < .03


def test_grows_steadily_with_shear_and_starts_again_after_the_event():
    m = run(rattled(FCC, 270, u=.05, cell=shear))
    d = dist(m)
    assert len(m.events) == 1
    i = m.events[0].reported // 9                                # first slice after the event
    assert (np.diff(d[:i]) > 0).all() and d[i - 1] > .06
    assert d[i] < .3 * d[i - 1]                                  # starts again
    assert (np.diff(d[i:]) > 0).all() and d[-1] > .1             # and keeps growing, although no second event comes


def test_expansion_does_not_count_as_shift():
    both = run(rattled(FCC, 90, u=.05, cell=lambda x: shear(x) * (1 + .05 * x)))
    np.testing.assert_allclose(dist(both), dist(run(rattled(FCC, 90, u=.05, cell=shear))), atol=.01)


def test_melting_goes_to_one():
    d = dist(run([*rattled(FCC, 27), *gas(500, FCC.cell[0, 0], 27)]))
    assert d[:3].max() < .02 and d[3:5].min() > .9 and d[5] == 0  # the liquid is the new reference


def test_loss_of_chemical_order_counts():                        # the pattern of all atoms does not change
    fr = [*rattled(B2, 27), *rattled(B2, 27, seed=1)]
    for a in fr[27:]:
        a.numbers = RNG(5).permutation(a.numbers)
    d = dist(run(fr))
    assert d[5] < .02 and d[:3].max() < .02 and d[3:5].min() > .2               # half the peaks stay: at most about 1 - 1/sqrt(2)


def test_from_a_liquid_only_crystallisation_shows():
    d = dist(run([*gas(500, FCC.cell[0, 0], 27), *rattled(FCC, 27)]))
    assert d[:3].max() == 0 and d[3:5].min() > .9 and d[5] < .02


def test_survives_replacement_of_every_element():
    pd = [*rattled(FCC, 18), *rattled(FCC, 18, seed=1)]
    for a in pd[18:]:
        a.numbers[:] = 78
    assert dist(run(pd)).max() < .02
    for a, g in zip(pd[18:], gas(500, FCC.cell[0, 0], 18)):
        a.positions = g.positions
    assert dist(run(pd))[-2:].min() > .9


def test_never_raises_an_event():
    m = run(rattled(FCC, 90, u=.05, cell=shear), shape=9, stretch=9, asym=9, lost=9, new=9, weak=10**6, coherent=0)
    assert dist(m)[-1] > .15 and not m.events
