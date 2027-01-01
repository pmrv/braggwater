"""Peaks of a powder diffractogram that split as the cell changes shape."""
from dataclasses import dataclass

import numpy as np

from .slices import reduced_q


@dataclass
class Fork:
    frame: int        # first frame of the first slice in which the branches are apart
    reported: int     # frame at which that was first confirmed
    q: float          # where the common peak was in that first slice, |G| (V/N)^(1/3)
    into: tuple       # positions of the branches when confirmed
    hkl: tuple        # one of the peaks, in the simulation cell

    kinds = ("fork",)                                             # so that it can be handled like an Event

    def __str__(self):
        return f"frame {self.frame}: peak at {self.q:.2f} forks into {', '.join(f'{x:.2f}' for x in self.into)}"


class Families:
    """Follows sets of peaks that the symmetry of a crystal puts at the same |q|.

    A set forks when a gap wider than ``width``, plus the shape noise of the box, opens in it for ``confirm`` slices
    in a row.  Its branches are then followed on their own; a branch that divides again until the slice after the fork
    was confirmed belongs to the same fork.  Sets that are already apart in the first slice start as separate branches.

    Only peaks of the total density count.  Superlattice peaks, which need contrast between elements, would repeat
    the same strain at places where the powder pattern shows nothing."""

    def __init__(self, sl, laue, width, confirm):
        n = len(laue.h) // 2
        self.hkl, self.width, self.confirm = laue.h[:n], width, confirm
        self.branch, self.pending = np.arange(n), {}
        for W in laue.ops:
            k = np.round(laue.h @ W)
            want = laue._key(k)
            m = laue.sort[np.minimum(np.searchsorted(laue.keys, want, sorter=laue.sort), 2 * n - 1)]
            hit = (laue.keys[m] == want)[:n]
            np.minimum.at(self.branch, np.flatnonzero(hit), m[:n][hit] % n)
        seen = sl.bragg[0][sl.peaks()]
        if seen.sum() >= 3:                                       # keep or drop whole families, by majority
            size = np.bincount(self.branch, minlength=n)
            keep = (np.bincount(self.branch, seen, n) > size / 2)[self.branch]
            self.hkl, self.branch = self.hkl[keep], self.branch[keep]
        self.origin = {}                                          # branch -> the fork that made it
        for _, parts in self._parts(reduced_q(self.hkl, sl.cell, sl.N), 0.0):
            self._divide(parts)

    def _parts(self, q, noise):
        """(branch, its groups of peaks) for all branches that have a gap."""
        order = np.lexsort((q, self.branch))
        for p in np.split(order, np.flatnonzero(np.diff(self.branch[order])) + 1):
            if len(p) < 2:
                continue
            cut = np.flatnonzero(np.diff(q[p]) > self.width + noise * q[p].mean()) + 1
            if len(cut):
                yield int(self.branch[p[0]]), np.split(p, cut)

    def _divide(self, parts, fork=None):
        for p in parts:
            self.branch[p] = self.branch.max() + 1
            self.origin[int(self.branch[p[0]])] = fork

    def update(self, sl, now, noise=0.0):
        """Forks confirmed by this slice; ``noise`` is the relative strain by which the box wobbles."""
        q = reduced_q(self.hkl, sl.cell, sl.N)
        split = dict(self._parts(q, noise))
        self.pending = {b: self.pending.get(b, []) + [(sl.start, float(np.mean(q[np.concatenate(p)])))] for b, p in split.items()}
        out = []
        for b, parts in split.items():
            if len(self.pending[b]) >= self.confirm:
                (frame, at), *_ = self.pending.pop(b)
                fork = self.origin.get(b)
                if fork is None or frame > fork.reported:         # else the same fork, opening further
                    fork = Fork(frame, now, at, (), tuple(int(x) for x in self.hkl[parts[0][0]]))
                    out.append(fork)
                self._divide(parts, fork)
                fork.into = tuple(sorted(float(q[self.branch == k].mean()) for k, f in self.origin.items()
                                         if f is fork and (self.branch == k).any()))
        return out
