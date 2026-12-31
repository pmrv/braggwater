# Examples

Short trajectories, compressed, that ASE and the command line read as they are. The maps were made with the commands below.

| file | content | frames |
|---|---|---|
| `sc_melting.extxyz.xz` | bcc Sc, 2000 atoms, heated from 1762 to 1852 K, with vacancies and interstitials that form by themselves | 300, 0.1 ps apart |
| `cu3au_disordering.extxyz.xz` | Cu3Au, 256 atoms, heated from 200 to 1000 K with atom swaps | 1500, 0.02 ps apart |
| `ni3al_shear.extxyz.xz` | Ni3Al, 2048 atoms, at 300 K, sheared from frame 80 on | 400, 0.5 ps apart |

```sh
braggwater examples/sc_melting.extxyz.xz --frames 30 --map sc_melting.png
# frame 180: melted

braggwater examples/cu3au_disordering.extxyz.xz --frames 90 --map cu3au_disordering.png
# frame 1260: order

braggwater examples/ni3al_shear.extxyz.xz --frames 10 --map ni3al_shear.png
# five forks from frame 140 on, and frame 200: shape
```

## Ni3Al under shear

Superlattice peaks show only in the pairs of elements, and are negative (blue) in Al-Ni. Dots mark forks, the dashed line the
`shape` event. There the reference is replaced and the distance starts again.

![Maps of sheared Ni3Al](ni3al_shear.png)

## Cu3Au losing its order

![Maps of Cu3Au on heating](cu3au_disordering.png)

## Sc melting

![Map of Sc through melting](sc_melting.png)
