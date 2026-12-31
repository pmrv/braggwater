# Related tools

What already exists in Python for detecting atomistic structure, and what each tool would and would not do for the
job of this package: watch one long run, under ramps, and say when the structure stopped being the same one.

Compiled on 31 December 2026 from web searches, documentation and abstracts; most papers were not read in full, and
none of the tools was benchmarked against Bragg Water. Corrections are welcome.

## Per-atom classifiers

They label each atom from its neighbours, so they locate defects, grains and fronts, which Bragg Water cannot. To get a
yes/no answer for a run, the fractions of labels must still be tracked and thresholded over time.

| tool | method | notes for this task |
|---|---|---|
| [OVITO](https://www.ovito.org/manual/reference/pipelines/modifiers/common_neighbor_analysis.html) | (adaptive) common neighbour analysis, [polyhedral template matching](https://www.ovito.org/manual/reference/pipelines/modifiers/polyhedral_template_matching.html) ([paper](https://arxiv.org/abs/1603.05143)), [diamond](https://www.ovito.org/manual/reference/pipelines/modifiers/identify_diamond.html) | fixed list of simple lattices; template matching also gives strain, orientation and some orderings (L1_0, L1_2, B2, ...). [Review of the methods](https://arxiv.org/abs/1202.5005) |
| [pyscal](https://github.com/pyscal/pyscal) / [pyscal3](https://pypi.org/project/pyscal3/) | Steinhardt parameters, CNA, Voronoi, solid/liquid by bond coherence ([paper](https://doi.org/10.21105/joss.01824)) | liquid/solid criterion needs a cutoff suited to the lattice; elements enter through short-range order |
| [freud](https://arxiv.org/abs/1906.06317) | order parameters, local environments, static structure factors | building blocks, general particles, fast |
| [DC3](https://arxiv.org/abs/2010.04815) | neural network trained on perfect lattices with synthetic noise | robust close to melting; lattices must be in the training set |
| [entropy fingerprint](https://arxiv.org/abs/1707.09892) | local pair-entropy per atom | separates liquid from solid without templates |

A [2026 review](https://arxiv.org/abs/2601.06339) covers local structure identification more broadly.

## Diffraction- and learning-based classifiers

| tool | method | notes for this task |
|---|---|---|
| [Ziletti et al. 2018](https://link.springer.com/10.1038/s41467-018-05169-6) | convolutional network on a calculated diffraction fingerprint | shows that diffraction survives strong disorder; names a class for a structure, not a change in a run |
| [ARISE](https://www.nature.com/articles/s41467-021-26511-5) (ai4materials) | Bayesian network on SOAP descriptors | many prototypes including binaries, with uncertainty |

## Symmetry finders

[spglib](https://arxiv.org/abs/1808.01590) and [AFLOW-SYM](https://arxiv.org/abs/1802.07977) return full space groups
with elements taken into account, which is much more than a Laue group. They work on one set of positions with a
distance tolerance, so a hot supercell has to be averaged first, and averaging positions fails once atoms diffuse or
swap. [Unit-cell detection from noisy particle data](https://arxiv.org/abs/2407.08808) addresses part of that.

## Scattering from trajectories

| tool | gives |
|---|---|
| [dynasor 2](https://arxiv.org/abs/2503.21957) | static and dynamic, total and partial structure factors, with prescribed or spherical q sampling |
| [LAMMPS `compute xrd` / `compute saed`](https://doc.lammps.org/compute_xrd.html) | diffraction intensities during the run |
| freud, MDAnalysis | static structure factors |

These calculate spectra and leave their interpretation to the user. The elastic part that Bragg Water uses to tell glass
from liquid is the long-time limit of what dynasor calculates as the intermediate scattering function.

## Detecting changes along a trajectory

| tool | method | notes for this task |
|---|---|---|
| [dupin](https://arxiv.org/abs/2312.15090) | change-point detection on any set of descriptors, offline and online | **closest relative.** The user chooses descriptors; a smooth ramp also moves most of them, so what counts as an event has to be decided there |
| [NEWMA](https://arxiv.org/abs/2006.08697) | model-free online change-point detection | general statistics, applied to MD in the paper |
| [calphy](https://arxiv.org/abs/2107.08980) | checks the solid fraction (pyscal) during free-energy runs | same purpose, limited to melting and freezing of a known lattice |
| [PDynA](https://github.com/WMD-group/PDynA) | tilting, distortion and order in perovskites ([paper](https://arxiv.org/abs/2305.11617)) | far more detail, one structure family |

## Where Bragg Water differs

The search found no tool that combines these points; it cannot prove that none exists.

- **No list of lattices and no training.** The run is compared with itself.
- **Ramps are factored out.** Fractional coordinates remove homogeneous strain, a Debye-Waller fit removes heating, and
  normalised partial intensities remove composition.
- **Strain is judged by symmetry:** a cell change is split into volume, symmetry-conserving and symmetry-breaking parts.
- **One criterion for liquid against every solid**, glasses included: the share of scattering that is frozen in.

Use something else if you need to know *where* in the cell something happened, *what* the new structure is beyond its
Laue group, changes that involve few atoms (a point defect, a small nucleus), or cells with fewer than about 100 atoms.
