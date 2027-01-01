"""Laue group of a diffractogram, and strain split by what that group allows."""
import numpy as np

# by order and by whether a 4- or 6-fold rotation is present
LAUE = {(48, 1): "m-3m", (24, 1): "6/mmm", (24, 0): "m-3", (16, 1): "4/mmm", (12, 1): "6/m", (12, 0): "-3m",
        (8, 1): "4/m", (8, 0): "mmm", (6, 0): "-3", (4, 0): "2/m", (2, 0): "-1"}


def spread(F):
    """Largest minus smallest principal logarithmic strain of the deformation gradient F."""
    ev = np.linalg.eigvalsh(F @ F.T)
    return float(np.log(ev[-1] / ev[0]) / 2) if ev[0] > 1e-9 * ev[-1] else np.inf      # inf: F is singular


class Laue:
    """Point group obeyed by the Bragg peaks of a slice (positions and intensities)."""

    def __init__(self, sl, metric_tol=0.015, int_tol=0.25):
        rec = np.linalg.inv(sl.cell).T
        use = sl.peaks()
        h = sl.hkl[use]
        I = np.vstack([sl.ENN / sl.N, sl.E[sl.judged] / sl.size[sl.judged, None]])[:, use]
        self.h, self.I = np.vstack([h, -h]), np.hstack([I, I])
        self.metric_tol, self.int_tol = metric_tol, int_tol
        self.keys = self._key(self.h)
        self.sort = np.argsort(self.keys)
        g = self.h @ rec
        self.ops, self.rec0 = [np.eye(3), -np.eye(3)], rec
        order = np.argsort(np.round(np.linalg.norm(g, axis=1), 6), kind="stable")
        basis = []
        for i in order:                          # three shortest non-coplanar peaks
            t = basis + [i]
            sv = np.linalg.svd(g[t] / np.linalg.norm(g[t], axis=1)[:, None], compute_uv=False)
            if sv[-1] > 0.2:
                basis = t
            if len(basis) == 3:
                break
        if len(basis) == 3:
            cand = self._candidates(g, basis, rec, metric_tol)
            res = [self.violation([W]) for W in cand]
            for tol in (1, .8, .65, .5, .35, .2):                 # tighten until the set is a group
                ops = [W for r, W in zip(res, cand) if r < tol]
                if len(ops) > 2 and self._closed(ops):
                    self.ops = ops
                    break
        # symmetrised reference: the group average of the metric is exactly invariant
        ri = np.linalg.inv(rec)
        M = np.array([ri @ W @ rec for W in self.ops])           # g' = g M
        ev, U = np.linalg.eigh(np.mean(M @ M.transpose(0, 2, 1), 0))
        P, Pi = (U * ev ** .5) @ U.T, (U * ev ** -.5) @ U.T
        self.R = np.array([Pi @ m @ P for m in M])
        self.cell0 = np.linalg.inv(rec @ P).T

    def violation(self, ops):
        """How far these peaks are from obeying the operations, in units of the tolerances."""
        return max(max(self.asymmetry(W) / self.int_tol, self._stretch(W) / self.metric_tol) for W in ops)

    def _candidates(self, g, basis, rec, tol):
        b = g[basis]
        G0 = b @ b.T
        n = np.sqrt(np.diag(G0))
        gn = np.linalg.norm(g, axis=1)
        im = [np.flatnonzero(abs(gn / x - 1) < 1.5 * tol) for x in n]
        out = []
        inv = np.linalg.inv(self.h[basis])
        for i in im[0]:
            j = im[1][abs(g[im[1]] @ g[i] - G0[0, 1]) < 3 * tol * n[0] * n[1]]
            k = im[2][abs(g[im[2]] @ g[i] - G0[0, 2]) < 3 * tol * n[0] * n[2]]
            jj, kk = np.nonzero(abs(g[j] @ g[k].T - G0[1, 2]) < 3 * tol * n[1] * n[2])
            out += [inv @ self.h[[i, a, c]] for a, c in zip(j[jj], k[kk])]
        return out

    def where(self, hkl):
        """Positions of this group's peaks (without their inverses) in a list of hkl that contains them."""
        keys = self._key(hkl)
        order = np.argsort(keys)
        return order[np.searchsorted(keys, self.keys[:len(self.h) // 2], sorter=order)]

    @staticmethod
    def _key(h):
        return (h.astype(np.int64) + (1 << 20)) @ np.array([1 << 42, 1 << 21, 1])

    def _stretch(self, W):
        return spread(np.linalg.solve(self.rec0, W @ self.rec0))

    @staticmethod
    def _closed(ops):
        A = np.array(ops)
        return all(np.abs((a @ A)[:, None] - A).max((2, 3)).min(1).max() < 1e-6 for a in A)

    def asymmetry(self, W, I=None):
        """Relative intensity mismatch of peaks connected by W; 1 if they do not coincide, or if there are none."""
        if not len(self.h):        # a polycrystal may have no peak of its own: it obeys no more than the group -1
            return 1.0
        x = self.h @ W
        k = np.round(x)
        I = self.I if I is None else I
        want = self._key(k)
        m = self.sort[np.minimum(np.searchsorted(self.keys, want, sorter=self.sort), len(want) - 1)]
        J = np.where((np.abs(x - k).max(1) < 0.05) & (self.keys[m] == want), I[:, m], 0)
        d = np.abs(I - J).sum(1) / np.maximum(np.abs(I).sum(1) + np.abs(J).sum(1), 1e-9)
        strong = np.abs(I).sum(1) > 0.05 * np.abs(I).sum(1).max()
        return float(d[strong].max())

    @property
    def name(self):
        axes = {round(np.trace(W) * np.sign(np.linalg.det(W))) for W in self.ops}   # 1: 4-fold, 2: 6-fold
        return LAUE.get((len(self.ops), int(bool(axes & {1, 2}))), f"order {len(self.ops)}")

    def strain(self, cell):
        """(volumetric, symmetry-conserving, symmetry-breaking) strain; shape parts as spreads."""
        F = np.linalg.solve(self.cell0, cell)
        ev, U = np.linalg.eigh(F @ F.T)
        eps = (U * np.log(ev) / 2) @ U.T
        vol = np.trace(eps)
        dev = eps - np.eye(3) * vol / 3
        sym = np.mean(self.R @ dev @ self.R.transpose(0, 2, 1), 0)
        return vol, np.ptp(np.linalg.eigvalsh(sym)), np.ptp(np.linalg.eigvalsh(dev - sym))
