# Bragg Water

[![PyPI](https://img.shields.io/pypi/v/braggwater)](https://pypi.org/project/braggwater/)
[![docs](https://app.readthedocs.org/projects/braggwater/badge/?version=latest)](https://braggwater.readthedocs.io/en/latest/?badge=latest)

Asserts that the structure in an MD or MC trajectory is still the one you started with.

Bragg Water averages element-resolved diffractograms over short time slices and compares each slice with a
reference. It stays silent under heating, compression and composition ramps, and reports

| kind | meaning |
|---|---|
| `melted` | any solid, glasses included, became liquid |
| `solidified` | a liquid became a glass |
| `crystallized`, `amorphized` | Bragg peaks appeared in a liquid or glass, or vanished in a solid |
| `shape` | cell shape change that breaks the crystal's symmetry (2.5 %), or a large one that keeps it (8 %) |
| `symmetry` | the peaks obey a higher Laue group, or clearly violate the old one |
| `order` | peaks lost or gained in some element-pair channel: chemical order, stacking, new structure |
| `demixed`, `mixed` | the elements of a liquid or glass separated, or mixed again |

It needs only numpy and scipy.

## Install

```sh
pip install braggwater          # `braggwater[ase]` adds trajectory reading, `braggwater[plot]` the maps as images
```

For development, clone the repository and run `pixi install`, then `pixi run test` and `pixi run lint`.

## Use

```python
from braggwater import Monitor

mon = Monitor(frames=30)              # 30 frames per slice; let a slice span at least 2 ps
for atoms in trajectory:              # ASE Atoms
    for event in mon.update(atoms):
        print(event)
mon.close()                           # returns a deviation that ran out of frames, if any
# frame 1800: shape+symmetry+order: crystal m-3m -> crystal 6/mmm (...)
```

- Without ASE: `mon.add(fractional_coordinates, element_labels, cell_rows)`.
- To see the run: `mon.map.plot("run.png")` or `mon.map.save("run.npz")`, one heat map per pair of elements.
- To choose what is reported: `Monitor(notify=("melted", "fork"))`. The default is every kind above, and `fork`: a peak that
  splits as the cell shears or stretches, often seen before the `shape` event.
- As an assertion: `Monitor(strict=True)` raises `StructureChanged` at the first event.
- On a file: `braggwater run.extxyz --frames 30 --strict --map run.png`.
- To be told at once: `Monitor(on_event=print)`, or any function that takes the event.
- Inside ASE dynamics: `dyn.attach(lambda: mon.update(atoms), interval=50)`, with `on_event` or `strict`.
- Inside LAMMPS: `braggwater.lammps.run(lmp, 100000, mon, every=50)`, which returns the events.

LAMMPS types are used as element labels there; any label that tells the species apart will do.

Every run also gets a continuous distance from its reference structure, `mon.history[i]["distance"]`.

See [docs/method.md](https://github.com/pmrv/braggwater/blob/main/docs/method.md) for how it decides, and [docs/usage.md](https://github.com/pmrv/braggwater/blob/main/docs/usage.md) for choosing
the slice length, reading the history, and known limits. [docs/related.md](https://github.com/pmrv/braggwater/blob/main/docs/related.md) compares it with
existing tools. `examples/` has a trajectory to try for every kind of ramp, and the documentation a
[gallery](https://braggwater.readthedocs.io/en/latest/gallery.html) of analysed runs.

## License

BSD 3-Clause, see [LICENSE](https://github.com/pmrv/braggwater/blob/main/LICENSE).
