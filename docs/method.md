# How changes are detected

The monitor cuts a run into short slices, turns each slice into an averaged diffractogram, and compares it with a
**reference slice** of the same run. A slice deviates if it fails one of a few checks. Two deviating slices in a row make an
event, and the newest slice becomes the reference. Nothing is compared with a library of structures.

It never looks at the powder pattern as a picture. Peaks are followed by their index on the simulation cell, so a peak
cannot be confused with a neighbour, and a moving peak is still the same peak.

## 1. From atoms to amplitudes

For every reciprocal vector G = (hkl) of the simulation cell and every element a, each frame gives one complex number

    rho_a(G, t) = sum over atoms j of element a of exp(-2 pi i hkl . s_j(t))

with fractional coordinates s. Both hkl and s are relative to the cell. **A homogeneous strain therefore leaves rho
unchanged**, and a volume change alone cannot trigger anything.

Drift of the centre of mass is removed first, by following atoms from frame to frame. Without this a sliding crystal
would look molten. The sums are computed on a mesh with B-splines and one FFT per element, up to
|G| (V/N)^(1/3) = 14.5, at O(N log N) cost. This reduced |G| is called q below.

## 2. From frames to a slice

A slice has 30 frames by default and should span at least 2 ps. Two spectra are formed for every pair of elements a, b:

    T_ab(G) = Re <rho_a rho_b*> / sqrt(N_a N_b)            all frames
    E_ab(G) = Re <rho_a>_first <rho_b>*_last / sqrt(N_a N_b)   first and last third

T is the ordinary diffractogram. E keeps only density that is still in the same place at the end of the slice. Atoms that
have moved on lose their phase and average out.

A G counts as a **Bragg peak** where |E| exceeds both 20 and 4 % of its limit for a perfect crystal, which grows with N.

## 3. Phase: liquid, glass or crystal

| question | measure | rule |
|---|---|---|
| liquid or solid | frozen fraction, sum E / sum T for q between 4 and 10 | liquid below 0.15; must exceed 0.225 to stop being one |
| glass or crystal | number of Bragg peaks | crystal with 3 or more |
| polycrystal | share of the frozen intensity on the strongest 1 % of all G | crystal above 35 %, even without 3 peaks, if the frozen fraction exceeds 0.4 |

The last rule asks for a frozen fraction because a slow liquid passes the 35 % as well: what is still frozen in it at the end of
the slice gathers on few G. In MD of 32 and 54 atoms such liquids had at most 0.37, but for one slice, and crystals without
3 peaks at least 0.50.

Each element that makes up at least 5 % (and 50 atoms) is also judged alone. One frozen element is enough for a solid, so a
host with a molten sublattice is not called liquid. A change of phase is an event: `melted`, `solidified`, `crystallized` or
`amorphized`.

*Example: aluminium heated through melting has a frozen fraction of 0.46 at 1121 K, 0.31 in the slice where it melts, and
0.00 in the next.*

## 4. Symmetry: read from the peaks

The rotations that a crystal obeys (its Laue group) are found from its own peaks, not from the box. Three short,
non-coplanar peaks are mapped onto all triples of peaks with equal lengths and angles. Each such map is a candidate. It is kept
if it sends every strong peak to a peak of similar intensity, in every pair of elements, and the kept maps must form a group. So
the choice and orientation of the supercell do not matter.

## 5. Shape: strain that the symmetry forbids

The cell is compared with that of the reference and the strain is split in three:

| part | example | reported above |
|---|---|---|
| volume | thermal expansion, pressure | never |
| shape change allowed by the symmetry | c/a drift of an hcp crystal | 8 % |
| shape change forbidden by the symmetry | cubic to tetragonal, any shear of a cubic crystal | 2.5 % |

Forbidden strain is what remains after averaging the strain over all rotations of the group. The limit for allowed strain
exists because a cell can go from fcc to bcc without ever leaving one tetragonal group. If the box wobbles within a slice, both
limits widen by the size of that wobble, by at most 2.5 %. An excess gives a `shape` event.

A `symmetry` event means that the intensities no longer obey the reference group (mismatch above 0.4), or that the
crystal has gained symmetry which the reference clearly violated. A polycrystal without any peak of its own counts as
violating every symmetry beyond -1, so a crystal that grows out of it is reported.

## 6. Order: peaks lost and gained

Heating weakens peaks as exp(-B q^2) without changing the structure. B is fitted for each element, to the upper envelope of
its peaks so that vanished peaks do not count as heating, and divided out. The rest is compared for each pair of elements:

| measure | meaning | deviates |
|---|---|---|
| `lost` | mean loss over the reference peaks, zero for a peak that keeps at least half its expected intensity | above 0.28 |
| `new` | share of Bragg intensity on peaks the reference did not have | above 0.25 |
| `weak_new` | number of new peaks, however weak, that do not sit right beside a strong one | 6 or more |
| `coherent` | fraction of the amplitude still in register, from the same fit at q = 0 | below 0.6 |

Any of them gives an `order` event. Pairs of elements are what make element identity count: when Cu3Au disorders, the
sum over all atoms does not change, but the superlattice peaks of Cu-Cu, Au-Au and Cu-Au vanish. A peak is new only if the
reference had enough atoms of those elements to show it, so a composition ramp from pure Pd is silent.

*Example: in Cu3Au on heating, `lost` is 0.009 at 769 K and 0.43 at 850 K.*

## 7. From deviations to events

1. The first deviating slice opens a candidate. If the next slice is normal, the candidate is dropped.
2. The second in a row confirms it. The event carries the frame of the first.
3. The newest slice becomes the reference, with its own symmetry.
4. If the next slices deviate again at once and the phase is the same, the event is extended instead of repeated.

Liquids and glasses have no lattice to compare. For them only demixing (`demixed`, `mixed`) and, in glasses, a shape change of
8 % are checked. `demixed` is the strongest long composition wave relative to c (1 - c) N, less 8 / (c (1 - c) N), which
is about the most that chance gives in a random mixture: 0 when mixed, about 1.6 for two equal slabs.

## 8. Forks: which peaks split

An event answers whether the structure is still the reference one. Under steady shear it does so once, because further
strain is allowed by the new, lower symmetry. `mon.forks` records the same strain in more detail:

1. Peaks that the symmetry of the starting crystal puts at one q form a family, such as the eight (111) peaks of fcc.
2. In each slice the family is sorted by q. A gap wider than 0.1 cuts it into branches. The gap must also exceed the wobble of the
   box within the slice.
3. A gap in two slices in a row, both of them crystals, is a fork. Each branch is then followed on its own and may fork again.
4. If a branch divides again before its fork is confirmed, or in the slice right after, that is the same fork.
5. After pure strain the families stay. After any other event they are formed anew.

Only peaks of the total density are used. Superlattice peaks would mark the same strain again where the pattern shows nothing.
High orders fork first, because a given strain moves a peak in proportion to its q. Forks are returned like events, but
never replace the reference.

## 9. Distance: one continuous number

`history[i]["distance"]` compares each slice with the reference:

    distance = 1 - c * sum_G x(G) y(G) w(G) / (|x| |y|)

x are the elastic intensities of the reference after the Debye-Waller fit of section 6, y those of the present slice, both
on the same hkl. w = 1 - d, where d is how far the peak has moved in q, not below 0. Volume is already removed from q. The worst
pair of elements counts. c is the `coherent` fraction, averaged over the elements by their share of the atoms, and applies to
the pattern of all atoms. So melting, a new structure and lost chemical order reduce the overlap, strain moves the peaks out of
it, and uniform expansion, heating and a changing number of atoms do neither.

After every structural event the reference is replaced, and the distance starts again at 0. Forks do not reset it. Under steady
strain it grows again after the reset, although the new symmetry allows that strain and no second event follows.

The scale is not the same for every change. Melting gives 1. When a B2 crystal loses all chemical order its fundamental peaks
stay, and the distance is only 0.25. In 37 of the 38 quiet test runs it stays
below 0.05. In the other, Mg under 10 GPa, it reaches 0.10 because the axial ratio drifts by 3.5 %. Vibrations that are
much stronger along one axis add a little, 0.07 in synthetic graphite at 0.3 Å.

It uses none of the thresholds and raises no event. Where it rises and no event follows, look at the map.

## 10. Worked example: Ni3Al under shear

| frame | what happens |
|---|---|
| 400 | shear begins |
| 690 | (222) forks, at q = 13.7 |
| 840 | (220) forks into three, at q = 11.2 |
| 930 | (111) forks, at q = 6.9 |
| 990 | forbidden strain 2.6 %: first deviating slice |
| 1020 | 2.8 %: second deviating slice, `shape` event dated 990, m-3m to mmm |
| 1050 | measured against the new reference, forbidden strain is 0.2 % |
| 1200, 1500 | (311) forks, then one of its branches forks again |
| 1980 | all further strain is allowed in mmm and below 8 %, so there is no second event |

## 11. What this cannot see

- *Where* something happens. A point defect or a small nucleus is averaged away; a molten layer was missed at 10 % of the cell and
  found at 20 %.
- Order that fades only in part: in B2 crystals a drop to S = 0.5 was silent, a drop to 0.4 was reported.
- Fast freezing and slow liquids are one question of patience. A melt that does not relax within a slice counts as a glass.
- Forks once the symmetry is gone. In sheared Cu they end at the slip, because the faulted crystal has no families left.
- Merging branches. They are not recorded.
- The distance is blind between a liquid and a glass, which have no peaks, and small for weak new peaks beside strong ones.

All thresholds are arguments of `Monitor`.
