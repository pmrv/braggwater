import numpy as np
import pytest
from test_mutations import FCC, gas, rattled

from braggwater import Fork, Monitor, StructureChanged


@pytest.fixture(scope="module")
def frames():
    """A crystal that is sheared until its peaks fork and its symmetry breaks, then melts."""
    return [*rattled(FCC, 180, u=.05, cell=lambda x: np.array([[1, .06 * x, 0], [.06 * x, 1, 0], [0, 0, 1]])),
            *gas(500, FCC.cell[0, 0], 27)]


def watch(frames, **kw):
    called = []
    m = Monitor(frames=9, on_event=called.append, **kw)
    got = [e for a in frames for e in m.update(a)]
    assert all(a is b for a, b in zip(got, called)) and len(got) == len(called)
    return m, got


def test_forks_and_events_come_out_of_the_same_iterator(frames):
    m, got = watch(frames)
    assert [e for e in got if isinstance(e, Fork)] == m.forks and m.forks
    assert [e.kinds for e in got if not isinstance(e, Fork)] == [("shape",), ("melted",)]
    assert [e.reported for e in got] == sorted(e.reported for e in got)


@pytest.mark.parametrize("notify,kinds", [("melted", {("melted",)}), (("fork", "melted"), {("fork",), ("melted",)}),
                                          (["shape"], {("shape",)}), ((), set())])
def test_selection_filters_the_news_but_not_the_record(frames, notify, kinds):
    m, got = watch(frames, notify=notify)
    assert {e.kinds for e in got} == kinds
    assert len(m.events) == 2 and m.forks


def test_strict_raises_for_chosen_events_and_never_for_forks(frames):
    m = Monitor(frames=9, strict=True, notify=("fork", "melted"))
    with pytest.raises(StructureChanged, match="melted"):
        for a in frames:
            m.update(a)
    assert m.forks and m.events[0].kinds == ("shape",)


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="melting"):
        Monitor(notify="melting")


def test_close_respects_the_selection(frames):
    for notify, n in (("melted", 1), ("fork", 0)):
        m, _ = watch(frames[:189], notify=notify)
        assert len(m.close()) == n and not m.events[-1].confirmed
