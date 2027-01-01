# Usage notes

## Slice length

This is the one choice that matters. `frames` times the interval between frames should

- be **at least about 2 ps** of MD. In shorter slices a dense or cool liquid may not have forgotten its
  structure, and is then reported as `amorphous` instead of `liquid`.
- be short compared with the ramp.
- contain at least about 10 frames, better 30.

For a supercooled liquid the answer depends on the slice length by nature: it is a solid on every time scale
shorter than its relaxation time. On cooling at constant rate, longer slices report freezing later.

In MC runs a slice should span enough sweeps for a liquid to decorrelate.

An event says that the structure stopped being the reference one. When a cell shears or stretches further, no second
event follows as long as the new symmetry holds and the further strain stays below the 8 % limit, which then counts from the
new reference. `mon.forks` has the finer record: every peak of the powder pattern that
splits, with frame, position and branches, and `update` returns each fork when it is confirmed. High orders fork first, often well before the `shape` event. Set the
resolution with `fork` (default 0.1 in |G| (V/N)^(1/3)). Only splitting by strain is recorded, not branches that merge,
and not splitting between peaks that the symmetry of the starting crystal does not relate.
Superlattice peaks are left out, as they would only repeat the same strain.

Starting with one sublattice vibrating very strongly (0.4 Å per direction in a synthetic B2 crystal) and then cooling can
be reported as `order`, because peaks appear that the reference could not show. Heating the same crystal is silent.

Starting inside a deeply supercooled liquid is ambiguous: the first slice may pass for a glass and later be reported
as `melted`. Start from the crystal or the hot liquid, or use longer slices.

## What you get

`Monitor.update` and `Monitor.add` return a list of news, `Event` and `Fork`. Both have `frame`, `reported` and `kinds`; a fork
has the kind `fork`. Choose what you hear of when you create the monitor:

```python
Monitor(notify=("melted", "crystallized", "fork"))     # default: all of braggwater.KINDS
```

This selects what is returned, what `on_event` gets and what `strict` raises for. `mon.events` and `mon.forks` always record
everything. Forks never raise. On the command line: `--notify melted fork`. If `on_event` itself raises, do not feed the
same monitor further: the slice in hand is not judged to the end.

On the command line `--strict` exits with 1 if an event was reported, else with 2 if the file was damaged or too short to
tell. What could be read of a damaged file is judged in any case.

An `Event` has:

- `frame`: first frame of the first deviating slice
- `reported`: frame at which it was confirmed, two slices later by default
- `settled`: end of the transformation so far
- `confirmed`: False for an event from `close()`, which had fewer than two slices to show itself; it may be the end of a
  transformation that was already reported
- `kinds`, `before`, `after`, and `details` with the numbers behind the decision

If a transformation goes on after it was reported, `events[-1]` is replaced by an updated event. It is returned
again, with the same `frame`, only if its `kinds` or `after` changed. Frames of an incomplete last slice are never
judged, so a change in the last one or two slices of a run needs `close()`, and one within the last slice is missed.

`Monitor.history` has one record per slice with `phase`, `frozen` (also `frozen_by_element`), `volume` per
atom, `conc` and `demixed`. Crystals add `laue` and, when compared with a crystal, `volume_strain` and the measures `lost`,
`new`, `weak_new`, `asym`, `coherent`, `shape`, `shape_sym`. Plot these to see how close a run is to a threshold.
`distance` is one continuous number: how far the slice is from the reference, 0 for the same structure and 1 for nothing in
common. It uses no threshold. After every structural event it starts again at 0, because the reference is replaced.

## Looking at a run

`mon.map` records the powder pattern of every slice, binned, for all atoms and for each pair of elements:

```python
mon.map.plot("run.png")                       # needs matplotlib; channels=["all", "Al-Ni"], elastic=True
mon.map.save("run.npz")                       # events, forks and distance included
Map.load("run.npz").plot("later.png")         # from braggwater import Map
mon.map["Al-Ni"], mon.map.q, mon.map.frame    # plain arrays, slices x bins
```

On the command line `--map run.png` or `--map run.npz` does the same. It costs 2 kB per slice and channel, so 10 000 slices of
a binary alloy take 80 MB. In `all` every atom counts the same, so superlattice peaks cancel there; they show in the pairs of
elements, and are negative in the pair of two different ones.

## Input rules

- Periodic in three directions.
- Keep the simulation box: the same crystal in a box of more or fewer unit cells is not recognised as the same. Turning the box,
  or describing it by other lattice vectors from one frame to the next, does no harm as long as atoms can be followed.
- Keep the order of atoms fixed between frames, or pass `ids` (all different) to `add`, so that drift can be removed. Changing
  elements (swaps, semi-grand MC) is fine. When an element comes up for the first time the slice starts again, so up to
  one slice of frames is left out. Atoms may come and go, but **if the count changes while the crystal
  drifts as a whole, `ids` are required**: a drifting crystal looks like a melting one otherwise.
- LAMMPS box flips are recognised and undone. The cell therefore grows ever more oblique inside the monitor under steady
  shear, and beyond a strain of 1 or 2 each frame takes longer, in proportion to the strain.
- Give the cell in a compact form, not tilted by more than one cell vector. Whether a weak new peak sits beside a strong
  one is judged on the mesh of the cell, and in a very oblique one diffuse scattering of defects can pass for `order`.

## Limits

- **Local changes** are averaged away. In tests a molten layer was reported from 20 % of the cell upwards, not at
  10 %. A stacking change was reported from four hexagonal layers in a stack of twelve, not from two.
- **Polycrystals** have Laue class -1, which forbids no strain, so only the 8 % limit applies to them. The same
  holds for truly triclinic crystals. Grains of fewer than about 1000 atoms cannot be told from a glass.
- **Glasses and liquids** are watched for melting, crystallisation, demixing and (glasses) 8 % shape change. One
  glass turning into another of the same composition is not reported.
- **Weak superstructures**: a lattice modulation is seen when it adds six peaks above 0.5 % of the maximum that do not
  touch a strong peak. These must also exceed an absolute intensity of 20, which is 10 % of the maximum with 200 atoms and
  0.5 % with 4000. In synthetic crystals a perovskite tilt was reported from 5 degrees, not at 2, and a
  dimerisation from 0.06 Å. A modulation that vanishes is reported only if it was strong: a tilt from about 7 degrees.
- **Small cells**: below about 50 to 100 atoms the absolute peak threshold hides Bragg peaks.
- **Dilute elements**: an element that makes up less than 5 % of the atoms is not judged, alone or paired with another; set
  this share with `dilute`. It still counts in the sum over all atoms. In cells of a few hundred atoms 5 % are so few that
  interstitials can still cause an event, as they did once in synthetic Fe250 with 28 C. Nor is its demixing judged.
- **Demixing in small liquids**: `demixed` is measured beyond the noise of a random mixture, which is large for few atoms.
  With 256 atoms at 50:50 weak composition waves stay unreported; two separate slabs are far above the limit.
- **Continuous disordering** is reported late: in a B2 crystal between order parameters 0.5 and 0.4, not when
  order starts to fall.
- **Displacements inside the unit cell** that keep the cell and the set of peaks must be large: in a B2 crystal a
  polar shift of one element is reported at 0.4 Å (0.14 a), not at 0.25 Å.
