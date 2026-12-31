"""braggwater: assert structural continuity of an MD/MC trajectory from time-sliced diffractograms.

    mon = Monitor()
    for atoms in trajectory:            # anything with .cell, .numbers and scaled positions
        for event in mon.update(atoms):
            print(event)                # or Monitor(strict=True) to raise StructureChanged

How it works.  For every reciprocal vector G = (hkl) of the simulation cell and every element a

    rho_a(G, t) = sum_{j in a} exp(-2 pi i hkl . s_j(t))      s: fractional coordinates

is averaged *as a complex amplitude* over the first and the last third of a short slice.  The cross
spectrum of the two averages keeps only density that is frozen on the slice's time scale:

    E_ab(G) = Re <rho_a>_first <rho_b>*_last / sqrt(N_a N_b)

E is the elastic (Bragg) diffractogram, T_ab = <rho_a rho_b*> / sqrt(N_a N_b) the total one.

* liquid or solid   sum E / sum T around the main peak: ~0 in a liquid, finite in every solid
* crystal or glass  Bragg peaks of E that scale with N
* volume            hkl does not see homogeneous strain, so volume change alone cannot trigger
* cell shape        strain is split with the Laue group that the peaks themselves obey; only the
                    part which that group forbids breaks symmetry (c/a drift of an hcp crystal
                    does not, c/a != 1 of a cubic crystal does)
* structure/order   peaks lost from or added to any element-pair channel, after a Debye-Waller fit
"""
from importlib.metadata import PackageNotFoundError, version

from .amplitudes import amplitudes
from .forks import Fork
from .maps import Map
from .monitor import KINDS, Event, Monitor, StructureChanged
from .slices import Slice
from .symmetry import Laue

try:
    __version__ = version("braggwater")
except PackageNotFoundError:      # run from a source tree that is not installed
    __version__ = "0+unknown"
__all__ = ["KINDS", "Event", "Fork", "Laue", "Map", "Monitor", "Slice", "StructureChanged", "amplitudes"]
