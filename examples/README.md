# Examples

One or more short trajectories for every kind of ramp in the benchmark. They are compressed; ASE and the command line read
them as they are. The maps were made with the commands below.

| ramp | file | content | frames | reported |
|---|---|---|---|---|
| heating | `sc_melting.extxyz.xz` | bcc Sc, 2000 atoms, 1762 to 1852 K, with vacancies and interstitials that form by themselves | 300, 0.1 ps apart | `melted` |
| heating | `cu3au_disordering.extxyz.xz` | Cu3Au, 256 atoms, 200 to 1000 K with atom swaps | 1500, 0.02 ps apart | `order` |
| cooling | `zr_cooling.extxyz.xz` | bcc Zr, 2000 atoms, 1230 to 690 K, turns into hcp | 360, 0.5 ps apart | `shape+symmetry+order`, 4 forks |
| pressure | `al_pressure.extxyz.xz` | fcc Al, 1080 atoms, 0 to 20 GPa at 300 K, loses 15 % of its volume | 400, 0.5 ps apart | nothing |
| chemical potential | `pdpt_exchange.extxyz.xz` | fcc Pd, 256 atoms, turns into Pt at 900 K | 1500, 0.02 ps apart | nothing |
| shear | `ni3al_shear.extxyz.xz` | Ni3Al, 2048 atoms, 300 K, sheared from frame 80 on | 400, 0.5 ps apart | `shape`, 5 forks |
| stretching | `cu_stretch.extxyz.xz` | fcc Cu, 1080 atoms, 300 K, stretched along [111] from frame 80 on | 400, 0.5 ps apart | `shape`, 5 forks |

```sh
braggwater examples/sc_melting.extxyz.xz --frames 30 --map sc_melting.png
braggwater examples/cu3au_disordering.extxyz.xz --frames 90 --map cu3au_disordering.png
braggwater examples/zr_cooling.extxyz.xz --frames 10 --map zr_cooling.png
braggwater examples/al_pressure.extxyz.xz --frames 10 --map al_pressure.png
braggwater examples/pdpt_exchange.extxyz.xz --frames 90 --map pdpt_exchange.png
braggwater examples/ni3al_shear.extxyz.xz --frames 10 --map ni3al_shear.png
braggwater examples/cu_stretch.extxyz.xz --frames 10 --map cu_stretch.png
```

Dots mark forks, a dashed line marks an event. At the event the reference is replaced, so the distance starts again.

## Heating: Sc melts

![Map of Sc through melting](sc_melting.png)

## Heating: Cu3Au loses its order

![Maps of Cu3Au on heating](cu3au_disordering.png)

## Cooling: Zr turns from bcc to hcp

![Map of Zr on cooling](zr_cooling.png)

## Pressure: Al is compressed

Peak positions are scaled by the volume per atom, so a pure change of volume leaves them in place.

![Map of Al under pressure](al_pressure.png)

## Chemical potential: Pd turns into Pt

Pd and Pt share the same lattice sites at random. The Pd-Pd peaks fade and the Pt-Pt peaks grow, but the pattern of all atoms
stays: a different composition, the same structure.

![Maps of Pd turning into Pt](pdpt_exchange.png)

## Shear: Ni3Al

Superlattice peaks show only in the pairs of elements, and are negative (blue) in Al-Ni.

![Maps of sheared Ni3Al](ni3al_shear.png)

## Stretching: Cu

![Map of stretched Cu](cu_stretch.png)
