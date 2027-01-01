"""Time-averaged, element-resolved diffractograms."""
from copy import copy
from itertools import combinations_with_replacement

import numpy as np

from .amplitudes import amplitudes
from .symmetry import spread


def reduced_q(hkl, cell, N):
    """|G| (V/N)^(1/3): unchanged by expansion, so that structures compare across volumes."""
    v = abs(np.linalg.det(cell)) / N
    return 2 * np.pi * np.linalg.norm(hkl @ np.linalg.inv(cell).T, axis=1) * v ** (1 / 3)


class Slice:
    """Averaged diffractogram of consecutive frames; first/last third kept apart."""

    def __init__(self, hkl, hmax, species, length, start, dilute=0.05):
        self.dilute = dilute
        self.hkl, self.hmax, self.species, self.length, self.start = hkl, hmax, species, length, start
        ns = len(species)
        self.pairs = list(combinations_with_replacement(range(ns), 2))
        self.amp = np.zeros((2, ns, len(hkl)), np.complex64)
        self.tot = np.zeros((len(self.pairs), len(hkl)), np.float32)
        self.channel = {(species[a], species[b]): i for i, (a, b) in enumerate(self.pairs)}
        self.n, self.cell, self.count, self.ends = 0, np.zeros((3, 3)), np.zeros(ns), np.zeros((2, 3, 3))
        self.parts = np.zeros((2, ns))            # atoms per element in the first and last third

    def add(self, s, z, cell):
        rho = np.zeros((len(self.species), len(self.hkl)), np.complex64)
        ind = tuple((self.hkl + [self.hmax[0], self.hmax[1], 0]).T)
        count = np.array([(z == sp).sum() for sp in self.species])
        self.count += count
        for a, sp in enumerate(self.species):
            m = z == sp
            if m.any():
                rho[a] = amplitudes(s[m], self.hmax)[ind]
        third = max(self.length // 3, 1)
        if self.n < third:
            self.amp[0] += rho / third
            self.ends[0] += cell / third
            self.parts[0] += count
        if self.n >= self.length - third:
            self.amp[1] += rho / third
            self.ends[1] += cell / third
            self.parts[1] += count
        for i, (a, b) in enumerate(self.pairs):
            self.tot[i] += (rho[a] * rho[b].conj()).real
        self.cell += cell
        self.n += 1

    def finish(self):
        self.cell /= self.n
        c = self.count / self.n
        self.N = c.sum()
        self.conc = c / self.N
        norm = [np.sqrt(max(c[a] * c[b], 1.0)) for a, b in self.pairs]
        A, B = self.amp
        self.E = np.array([(A[a] * B[b].conj() + A[b] * B[a].conj()).real / 2 / m
                           for (a, b), m in zip(self.pairs, norm)], np.float32)
        self.T = np.array([t / self.n / m for t, m in zip(self.tot, norm)], np.float32)
        self.ENN = (A.sum(0) * B.sum(0).conj()).real / self.N
        mult = [1 if a == b else 2 for a, b in self.pairs]
        self.TNN = sum(k * m * t for k, m, t in zip(mult, norm, self.T)) / self.N
        self.size = np.array(norm)
        v = abs(np.linalg.det(self.cell)) / self.N
        self.volume = v
        self.known = np.ones(len(self.hkl), bool)
        self.q = reduced_q(self.hkl, self.cell, self.N)
        self.wobble = spread(np.linalg.solve(*self.ends))         # shape noise (or drift) inside the slice
        del self.amp, self.tot
        w = (self.q > 4) & (self.q < 10)        # around the main peak, q in units of (N/V)^(1/3)
        self.frozen = float(self.ENN[w].sum() / self.TNN[w].sum())
        diag = [self.channel[a, a] for a in self.species]
        self.frozen_by_element = [float(self.E[k][w].sum() / max(self.T[k][w].sum(), 1e-9)) for k in diag]
        # share of the frozen intensity on the strongest 1 % of vectors: near 1 in crystals, also powders of
        # many grains whose single peaks are weak; about 0.2 in a glass
        e = np.sort(np.clip(self.ENN[self.q > 4], 0, None))[::-1]
        self.peaked = float(e[:max(len(e) // 100, 1)].sum() / max(e.sum(), 1e-9))
        self.demixed = self._demixed(c, norm)
        # Bragg peaks: a finite fraction of the N^2 limit, and far above speckle
        self.bragg = np.array([self._peaks(self.ENN, self.N)]
                              + [self._peaks(e, m) for e, m in zip(self.E, self.size)])
        # a dilute element follows single atoms, not the structure: one that hops would break the symmetry of its host;
        # one that is away for a third of the slice has no elastic intensity
        share = np.min([self.conc, *(self.parts / self.parts.sum(1, keepdims=True))], 0)
        self.judged = np.array([min(share[a], share[b]) >= self.dilute for a, b in self.pairs])
        return self

    def peaks(self):
        """Where all atoms, or a pair of elements that is not dilute, have a Bragg peak."""
        return self.bragg[np.append(True, self.judged)].any(0)

    def _demixed(self, c, norm):
        """Longest composition waves relative to c (1 - c) N, beyond the noise of a random mixture: 1.6 for two equal
        slabs, 0 in a mixture."""
        low = self.q < 3
        worst = 0.0
        for a in range(len(c)):
            x = c[a] / self.N
            n = x * (1 - x) * self.N
            if n < 20 or min(x, 1 - x) < self.dilute or not low.any():
                continue
            cross = sum(self.T[i][low] * norm[i] for i, p in enumerate(self.pairs) if a in p)     # <rho_a rho*>
            own = self.T[self.channel[self.species[a], self.species[a]]][low] * c[a]
            wave = own - 2 * x * cross + x ** 2 * self.TNN[low] * self.N
            worst = max(worst, float(wave.max()) / n ** 2 - 8 / n)          # mixed liquids stay below about 8 / n
        return worst

    def on(self, hkl):
        """The same slice on another set of hkl; vectors that were not measured have known = False."""
        if hkl is self.hkl:
            return self
        out = copy(self)
        at = {tuple(h): i for i, h in enumerate(self.hkl)}
        idx = np.array([at.get(tuple(h), -1) for h in hkl])
        out.hkl, out.q, has = hkl, reduced_q(hkl, self.cell, self.N), idx >= 0
        for name in ("E", "T", "ENN", "TNN", "bragg", "known"):
            setattr(out, name, np.where(has, getattr(self, name)[..., idx], 0).astype(getattr(self, name).dtype))
        return out

    @staticmethod
    def _peaks(e, n):
        return np.abs(e) > max(0.04 * n, 20.0)

    def profile(self, kind="T", channel=None, bins=None):
        """Powder diffractogram S(q) on volume-reduced q; channel None = all atoms, else pair index."""
        bins = np.linspace(2, 14, 241) if bins is None else bins
        y = getattr(self, kind + "NN") if channel is None else getattr(self, kind)[channel]
        cnt = np.histogram(self.q, bins)[0]
        return np.histogram(self.q, bins, weights=y)[0] / np.maximum(cnt, 1)
