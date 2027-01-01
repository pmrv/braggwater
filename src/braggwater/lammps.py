"""Watch a running LAMMPS simulation through its Python interface.  LAMMPS is not a dependency."""
import numpy as np


def frame(lmp):
    """Fractional coordinates (ordered by atom id), types and cell rows of a ``lammps.lammps`` instance."""
    n = lmp.get_natoms()
    x = np.array(lmp.gather_atoms("x", 1, 3), float).reshape(n, 3)
    types = np.array(lmp.gather_atoms("type", 0, 1), int)
    lo, hi, xy, yz, xz, *_ = lmp.extract_box()
    cell = np.array([[hi[0] - lo[0], 0, 0], [xy, hi[1] - lo[1], 0], [xz, yz, hi[2] - lo[2]]])
    return (x - np.array(lo)) @ np.linalg.inv(cell), types, cell


def run(lmp, steps, monitor, every=50):
    """Run ``steps`` MD steps and return the events and forks that the monitor notifies of.  Ramps span the whole run.

    To act during the run, give the monitor ``on_event`` or ``strict``.  LAMMPS is set up anew after every chunk that
    brought news, so a callback may change fixes or potentials.  Call ``monitor.close()`` after the last run for a change
    that ran out of frames.

    Needs consecutive atom ids (``reset_atoms id`` after insertions or deletions).
    """
    if every < 1:
        raise ValueError("need every >= 1")
    start = int(lmp.extract_global("ntimestep"))
    done, events, news = 0, [], True
    while done < steps:
        n = min(every, steps - done)
        lmp.command(f"run {n} start {start} stop {start + steps} pre {'yes' if news else 'no'} post no")
        done += n
        news = monitor.add(*frame(lmp))
        events += news
    return events
