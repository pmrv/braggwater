"""Slice-by-slice comparison with a reference, and the events that follow from it."""
from dataclasses import dataclass, field, replace

import numpy as np

from .forks import Families
from .maps import Map
from .slices import Slice
from .symmetry import Laue, spread

KINDS = ("melted", "solidified", "amorphized", "crystallized", "shape", "symmetry", "order", "demixed", "mixed", "fork")


class StructureChanged(AssertionError):
    """Raised in strict mode at the first confirmed discontinuity."""


@dataclass
class Event:
    frame: int        # first frame of the first slice that violates continuity
    reported: int     # frame at which the event was confirmed
    kinds: tuple      # one or more of KINDS, except fork
    before: str
    after: str
    details: dict = field(default_factory=dict)
    settled: int = 0  # end of the transformation so far
    confirmed: bool = True

    def __post_init__(self):
        self.settled = self.settled or self.reported

    def __str__(self):
        d = ", ".join(f"{k}={v:.3g}" for k, v in self.details.items())
        mark = "" if self.confirmed else " (unconfirmed)"
        return f"frame {self.frame}: {'+'.join(self.kinds)}{mark}: {self.before} -> {self.after} ({d})"


class Monitor:
    """Feed frames; get events.  Memory is O(N) plus, per slice, a record in ``history`` and 2 kB per channel in ``map``.

    frames    frames per slice; let it span at least ~2 ps of MD, or a liquid still looks frozen
    confirm   consecutive deviating slices needed to report
    liquid    frozen fraction below which a slice is liquid (1.5 times this to leave the liquid)
    shape     symmetry-breaking strain that is reported (c/a - 1 or shear angle)
    stretch   symmetry-conserving shape change that is reported; thermal c/a drift stays far below it,
              but a Bain path fcc -> bcc can run entirely inside 4/mmm
    lost, new, weak, coherent   see compare(); weak is a number of peaks
    asym      mismatch of intensities that the reference group makes equal, above which ``symmetry`` is reported
    dilute    share of the atoms below which an element is not judged, alone or in pairs; it still counts in the sum
              over all atoms
    qmax      range of |G| (V/N)^(1/3) that is computed, at least 10; the cost grows with its cube
    fork      distance in |G| (V/N)^(1/3) at which the branches of a peak count as apart; see ``forks``
    notify    kinds to hear about, any of KINDS, e.g. ("melted", "fork"); default all.  An event with several kinds is
              passed on if one of them is chosen.  This only selects what update() returns, what on_event gets and what
              strict raises: ``events`` and ``forks`` always record everything
    strict    raise StructureChanged at the first event that is notified; forks never raise
    on_event  function called with everything that is notified, for use where return values are dropped

    ``events`` lists structural changes.  ``forks`` lists every peak that splits while the cell shears or stretches,
    a finer record of the same strain.  update() returns both, a Fork has ``kinds`` ("fork",).
    ``history[i]["distance"]`` is one continuous number per slice, the distance from the reference; it starts again at 0
    after every event, and uses none of the thresholds.  ``map`` holds the binned diffractograms of all slices:
    mon.map.plot("run.png").
    """

    def __init__(self, frames=30, confirm=2, liquid=0.15, shape=0.025, stretch=0.08, lost=0.28, new=0.25, weak=6,
                 asym=0.4, coherent=0.6, dilute=0.05, qmax=14.5, fork=0.1, notify=None,
                 strict=False, on_event=None):
        if frames < 6 or confirm < 1:
            raise ValueError("need frames >= 6 (three separate thirds) and confirm >= 1")
        if not qmax >= 10:
            raise ValueError("need qmax >= 10: the peaks below tell a solid from a liquid")
        self.p = dict(liquid=liquid, shape=shape, stretch=stretch, lost=lost, new=new, weak=weak, asym=asym, coherent=coherent)
        self.frames, self.confirm, self.qmax, self.strict, self.dilute = frames, confirm, qmax, strict, dilute
        self.on_event = on_event
        self.notify = set(KINDS if notify is None else [notify] if isinstance(notify, str) else notify)
        if self.notify - set(KINDS):
            raise ValueError(f"cannot notify of {sorted(self.notify - set(KINDS))}, only of {KINDS}")
        self.slice = self.ref = self.laue = self.last = self.hkl = None
        self.frame, self.bad, self.history, self.events = 0, [], [], []
        self.species = self.ids = self.families = self.box = None
        self.basis, self.shift = np.eye(3), np.zeros(3)           # lattice vectors of the box in those of the first frame
        self.fork, self.forks, self.names = fork, [], {}
        self.map = Map(self.events, self.forks)

    # --- input
    def update(self, atoms):
        """Add an ASE Atoms (or compatible) frame."""
        if hasattr(atoms, "symbols") and not self.names.keys() >= set(np.asarray(atoms.numbers).tolist()):
            self.names.update(zip(atoms.numbers, atoms.symbols))
        return self.add(atoms.get_scaled_positions(wrap=False), atoms.numbers, np.asarray(atoms.cell))

    def add(self, s, z, cell, ids=None):
        """Add a frame: fractional coordinates, element labels, cell rows.

        Drift of the centre of mass is removed by following atoms from frame to frame: by ``ids`` if given,
        else by position in the array.  Without ids it is not removed between frames of different length."""
        s, z, cell = np.array(s, float), np.asarray(z), np.array(cell, float)      # copies: callers reuse buffers
        if s.ndim != 2 or s.shape[1] != 3 or z.shape != (len(s),) or cell.shape != (3, 3) or not len(s):
            raise ValueError(f"expected (N, 3), (N,) and (3, 3) arrays, got {s.shape}, {z.shape}, {cell.shape}")
        if not (np.isfinite(s).all() and np.isfinite(cell).all()) or \
                abs(np.linalg.det(cell)) <= 1e-9 * np.prod(np.linalg.norm(cell, axis=1)):
            raise ValueError("coordinates and cell must be finite, and the cell must have a volume")
        if ids is not None and (np.shape(ids) != (len(s),) or len(np.unique(ids)) < len(s)):
            raise ValueError(f"expected {len(s)} different ids, got {len(np.unique(ids))} in shape {np.shape(ids)}")
        s, cell = self._unflip(s, cell, ids)
        R = np.linalg.qr(cell.T, mode="r").T                      # lower triangular: a box that turns is the same box
        cell = R * np.sign(np.diag(R))
        now, before = self._pairs(ids, len(s))
        if len(now):
            self.shift = self.shift + self._drift(s[now] - self.last[before], cell)
        self.last, self.ids = s, None if ids is None else np.array(ids)
        if self.slice is not None and len(np.setdiff1d(z, self.species)):
            self.slice = None                                     # an element came up: start the slice again with it
        if self.slice is None:
            new = np.unique(z)
            self.species = new if self.species is None else np.union1d(self.species, new)
            self._grid(cell, len(s))
            self.slice = Slice(self.hkl, self.hmax, self.species, self.frames, self.frame, self.dilute)
        self.slice.add(s - self.shift, z, cell)
        self.frame += 1
        if self.slice.n < self.frames:
            return []
        sl, self.slice = self.slice.finish(), None
        return self._judge(sl)

    def _pairs(self, ids, n):
        """Indices of the same atoms in this frame of n atoms and in the last one; empty if that is not known."""
        if self.last is None:
            return [], []
        if ids is not None and self.ids is not None:
            return np.intersect1d(ids, self.ids, return_indices=True)[1:]
        every = np.arange(n if n == len(self.last) else 0)
        return every, every

    def _unflip(self, s, cell, ids):
        """Coordinates and cell in the lattice vectors of the first frame, whatever others the box has been given since."""
        if self.box is not None:
            M = np.round(cell @ np.linalg.inv(self.box))          # box flips are unimodular
            if abs(round(np.linalg.det(M))) == 1 and (M != np.eye(3)).any():
                # in a very oblique cell mere noise can round to such an M: a true flip is undone by it
                flip = spread(np.linalg.solve(self.box, np.linalg.solve(M, cell))) < spread(np.linalg.solve(self.box, cell))
                now, before = self._pairs(ids, len(s))
                if len(now):                                      # swapped or reversed vectors show in the atoms alone
                    move = []
                    for B in (self.basis, M @ self.basis):
                        d, c = s[now] @ B - self.last[before], np.linalg.solve(B, cell)
                        d -= self._drift(d, c)
                        move.append(np.median(np.linalg.norm((d - np.round(d)) @ c, axis=1)))
                    if 2 * min(move) < max(move):                 # else no atom is where it was, as in MC of a gas
                        flip = move[1] < move[0]
                if flip:
                    self.basis = M @ self.basis
        self.box = cell
        return s @ self.basis, np.linalg.solve(self.basis, cell)

    @staticmethod
    def _drift(d, cell):
        """Common displacement of the atoms; those that hopped or changed index do not count."""
        limit = 0.4 * (abs(np.linalg.det(cell)) / len(d)) ** (1 / 3)
        d = d - np.round(d)
        for guess in (0.0, np.median(d, 0)):
            x = d - guess
            x -= np.round(x)
            near = np.linalg.norm(x @ cell, axis=1) < limit
            if near.mean() > 0.5:
                return guess + x[near].mean(0)
        return 0.0

    def _grid(self, cell, N):
        """Choose the hkl; again when the density of atoms per cell has moved the covered range by 10 %."""
        if self.hkl is not None and self._coverage(cell, N) < 0.1:
            return
        rec = np.linalg.inv(cell).T * 2 * np.pi * (abs(np.linalg.det(cell)) / N) ** (1 / 3)
        self.hmax = np.floor(self.qmax * np.linalg.norm(np.linalg.inv(rec), axis=0)).astype(int)
        H, K, L = self.hmax
        h = np.stack(np.meshgrid(np.arange(-H, H + 1), np.arange(-K, K + 1), np.arange(L + 1),
                                 indexing="ij"), -1).reshape(-1, 3)
        half = (h[:, 2] > 0) | ((h[:, 2] == 0) & ((h[:, 1] > 0) | ((h[:, 1] == 0) & (h[:, 0] > 0))))
        self.hkl = h[half & (np.linalg.norm(h @ rec, axis=1) < self.qmax)]
        self.grid = cell, N
        if self.ref is not None:                                  # never drop a peak of the reference
            peaks = self.ref.hkl[self.ref.bragg.any(0)]
            self.hkl = np.unique(np.vstack([self.hkl, peaks]), axis=0)
            self.hmax = np.maximum(self.hmax, np.abs(peaks).max(0, initial=0))
            self.ref = self.ref.on(self.hkl)

    def _coverage(self, cell, N):
        """Largest relative change of any reduced |q| since the hkl were chosen."""
        cell0, N0 = self.grid
        F = np.linalg.solve(cell0, cell) * (abs(np.linalg.det(cell0)) / N0 * N / abs(np.linalg.det(cell))) ** (1 / 3)
        return np.abs(np.linalg.svd(F, compute_uv=False) - 1).max()

    # --- analysis
    def phase(self, sl):
        # hysteresis: a liquid must freeze clearly before it counts as solid
        limit = self.p["liquid"] * (1.5 if self.ref is not None and self.ref_phase == "liquid" else 1)
        parts = [f for f, c in zip(sl.frozen_by_element, sl.conc) if c >= self.dilute and c * sl.N >= 50]
        solid = max([sl.frozen, *parts])
        if solid < limit:                                         # a solid host may hold a molten sublattice
            return "liquid"
        # without peaks only a clearly frozen slice can be a (poly)crystal: what a slow liquid still has frozen
        # gathers on few vectors too
        return "crystal" if sl.bragg[0].sum() >= 3 or sl.peaked > 0.35 and solid > 0.4 else "amorphous"

    def _slack(self, sl):
        """Widening of the strain limits for shape noise; capped, or a fast ramp would excuse itself."""
        return min(sl.wobble, self.p["shape"])

    @staticmethod
    def _decay(ref, sl, r, k):
        """Fit log(E / E_ref) = a - b q^2 to the upper envelope of one element's peaks: peaks that vanish
        altogether must not be mistaken for thermal decay."""
        p = ref.bragg[r + 1]
        x = ref.q[p] ** 2
        y = np.log(np.clip(sl.E[k][p] / ref.E[r][p] * ref.size[r] / sl.size[k], 1e-3, None))
        X = np.stack([np.ones_like(x), x], 1)
        top = y > y.max() - 1.5 - 2 * np.ptp(x) / max(x.max(), 1)
        w = np.where(top, 1.0, 1e-3)
        for _ in range(30):
            c = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
            d = y - X @ c
            w = np.sqrt(np.where(d > 0, 0.85, 0.15) / np.maximum(np.abs(d), 0.02))
        return c

    def _fits(self, sl):
        """_decay() of each element with enough atoms and peaks, and the mean of these for all others."""
        ref, fits = self.ref, {}
        for a in sl.species:
            r, k = ref.channel.get((a, a)), sl.channel[a, a]
            if r is not None and ref.judged[r] and sl.judged[k] and ref.bragg[r + 1].sum() >= 3 \
                    and min(sl.size[k], ref.size[r]) >= 20:
                fits[a] = self._decay(ref, sl, r, k)
        return fits, np.mean(list(fits.values()), 0) if fits else np.zeros(2)

    @staticmethod
    def _beside(h, peaks):
        """Which h are direct neighbours of a peak or of its inverse on the mesh."""
        d = h[:, None] - np.vstack([peaks, -peaks])
        return (np.abs(d).max(2) == 1).any(1)

    def compare(self, sl):
        """Deviation of a crystal slice from the reference, per pair of elements.

        coherent  worst element: amplitude fraction still in register (Debye-Waller fit at q -> 0)
        lost      worst channel: share of reference peaks missing after the Debye-Waller correction
        new       worst channel: share of Bragg intensity on peaks the reference did not have
        weak_new  worst channel: number of such peaks, however weak, that stand apart from strong ones
        """
        ref, (fits, host) = self.ref, self._fits(sl)
        out = {"coherent": min([1.0, *(float(np.exp(min(c[0], 0) / 2)) for c in fits.values())]),
               "lost": 0.0, "new": 0.0, "weak_new": 0}
        known = ref.bragg.any(0)
        for (a, b), k in sl.channel.items():
            if not sl.judged[k]:
                continue
            r, n = ref.channel.get((a, b)), sl.size[k]
            e, peak = sl.E[k] / n, sl.bragg[k + 1]
            if r is None:        # an element the reference did not have may only use peaks already there
                e0, had = np.zeros_like(e), known
            elif not ref.judged[r]:                               # nor may one that was dilute, but for its own peaks
                e0, had = np.zeros_like(e), known | ref.bragg[r + 1]
            else:
                e0, had = ref.E[r] / ref.size[r], ref.bragg[r + 1]
            c = (fits.get(a, host) + fits.get(b, host)) / 2
            e0 = e0 * np.exp(np.clip(c[0] + c[1] * ref.q ** 2, -5, 1))
            see = had & (np.abs(e0) * n > 20)                     # peaks that should still be visible
            if see.sum() >= 3:
                out["lost"] = max(out["lost"], float(np.mean(1 - np.clip(e[see] / e0[see] / .5, 0, 1))))
            # new means absent from a reference that could have shown it: a channel that was still dilute could not
            fresh = ~had & ref.known & (e * (ref.size[r] if r is not None else n) > 30)
            if (peak & ref.known).any() and had.any():
                out["new"] = max(out["new"], float(np.abs(e[peak & fresh]).sum() / np.abs(e[peak & ref.known]).sum()))
            weak = fresh & ~known & (e > max(0.005, 20 / n)) & (np.abs(e0) < 0.25 * e)
            if weak.any():                                        # diffuse scattering of defects hugs the peaks
                weak[weak] = ~self._beside(ref.hkl[weak], ref.hkl[known | sl.bragg.any(0)])
            out["weak_new"] = max(out["weak_new"], int(weak.sum()))
        return out

    def distance(self, sl):
        """Continuous distance from the reference slice: 0 the same structure, 1 nothing in common.  The reference is
        the first slice of the run, and after every structural event the slice that confirmed it.

        One minus the overlap (cosine) of the elastic intensities on the hkl mesh, after a Debye-Waller fit and for the
        worst pair of elements, times the share of the amplitude that is still in register.  A peak that has moved by d in
        |G| (V/N)^(1/3) counts 1 - d.  Changes of volume or of the number of atoms and heating leave it near 0.  Liquids
        and glasses have no peaks, so from one of those only crystallisation shows."""
        ref, (fits, host) = self.ref, self._fits(sl)
        near = 1 - np.minimum(np.abs(sl.q * (sl.N / ref.N) ** (1 / 3) - ref.q), 1)      # both per atom of the reference
        share = [sl.conc[list(sl.species).index(a)] for a in fits]
        left = np.exp(np.average([min(c[0], 0) for c in fits.values()], weights=share) / 2) if sum(share) > 0 else 1.0

        def apart(x, y, had, has, B):
            use = (had | has) & ref.known
            x, y = x[use] * np.exp(np.clip(B * ref.q[use] ** 2, -5, 1)), y[use]
            size = np.linalg.norm(x) * np.linalg.norm(y)
            return 1 - float(np.clip((x * y * near[use]).sum() / max(size, 1e-12), 0, 1)) if use.any() else 0.0

        out = [apart(ref.ENN, sl.ENN, ref.bragg[0], sl.bragg[0], host[1])]      # all atoms, also after a change of element
        if out[0] < 1:                                            # the overlap knows the shape of a pattern, not its strength
            out[0] = 1 - (1 - out[0]) * left
        for (a, b), k in sl.channel.items():
            r = ref.channel.get((a, b))
            if r is not None and ref.judged[r] and sl.judged[k] and min(ref.size[r], sl.size[k]) >= 20:
                out.append(apart(ref.E[r], sl.E[k], ref.bragg[r + 1], sl.bragg[k + 1],
                                 (fits.get(a, host)[1] + fits.get(b, host)[1]) / 2))
        return max(out)

    def _deviations(self, sl, phase, laue):
        """Kinds of change that this slice shows against the reference, and the numbers behind them."""
        kinds, det = [], {}
        old = self.ref_phase
        if phase != old:
            kinds.append({"liquid": "melted", "amorphous": "amorphized", "crystal": "crystallized"}[phase]
                         if not (old == "liquid" and phase == "amorphous") else "solidified")
            det["frozen"] = sl.frozen
        elif phase == "crystal":
            det = self.compare(sl)
            det["volume_strain"], det["shape_sym"], det["shape"] = map(float, self.laue.strain(sl.cell))
            det["asym"] = self._asym(sl)
            slack = self._slack(sl)
            if det["shape"] > self.p["shape"] + slack or det["shape_sym"] > self.p["stretch"] + slack:
                kinds.append("shape")
            if len(laue.ops) > len(self.laue.ops) and self.laue.violation(laue.ops) > 1.5 \
                    or det["asym"] > self.p["asym"]:
                kinds.append("symmetry")
            if det["lost"] > self.p["lost"] or det["new"] > self.p["new"] \
                    or det["coherent"] < self.p["coherent"] or det["weak_new"] >= self.p["weak"]:
                kinds.append("order")
        else:                                                     # no lattice: composition waves and cell shape
            det = {"demixed": sl.demixed, "shape": spread(np.linalg.solve(self.ref.cell, sl.cell))}
            if sl.demixed > 0.05 and self.ref.demixed < 0.05 or sl.demixed < 0.02 and self.ref.demixed > 0.05:
                kinds.append("demixed" if sl.demixed > 0.05 else "mixed")
            if phase == "amorphous" and det["shape"] > self.p["stretch"] + self._slack(sl):
                kinds.append("shape")
        return kinds, det

    def _judge(self, sl):
        phase = self.phase(sl)
        rec = dict(frame=sl.start, phase=phase, frozen=sl.frozen, volume=sl.volume, conc=sl.conc,
                   frozen_by_element=sl.frozen_by_element, demixed=sl.demixed)
        laue = None
        if phase == "crystal":
            laue = Laue(sl, metric_tol=min(0.6 * self.p["shape"], 0.04) + min(self._slack(sl), 0.04))
            rec["laue"] = laue.name
        rec["distance"] = 0.0 if self.ref is None else self.distance(sl)
        self.map.add(sl, rec["distance"], self.names)
        kinds, det = [], {}
        if self.ref is not None:
            kinds, det = self._deviations(sl, phase, laue)
            rec.update(det)
        rec["kinds"] = tuple(kinds)
        self.history.append(rec)
        out = []
        if phase == "crystal" and self.families is not None:
            new = self.families.update(sl, sl.start + sl.length, self._slack(sl))
            self.forks += new
            out = [y for x in new for y in self._tell(x)]
        elif self.families is not None:
            self.families.pending = {}                            # the slices of a fork must be in a row
        if self.ref is None:
            self._set(sl, phase, laue)
            self._follow(sl, phase, laue)
            return out
        if not kinds:
            self.bad = []
            return out
        self.bad.append(rec)
        self.last_judged = sl, phase, laue, det
        if len(self.bad) < self.confirm:
            return out

        ev = self._event(sl, phase, laue, det)
        self.bad = []
        same_phase = self.ref_phase == phase
        self._set(sl, phase, laue)
        if set(ev.kinds) - {"shape"} or self.families is None:     # after pure strain the old peaks are still the parents
            self._follow(sl, phase, laue)
        prev = self.events[-1] if self.events else None
        if prev and prev.settled == ev.frame and same_phase:      # the same transformation, still going on
            kinds = tuple(dict.fromkeys(prev.kinds + ev.kinds))
            told = kinds == prev.kinds and ev.after == prev.after
            ev = replace(prev, kinds=kinds, after=ev.after, settled=ev.reported, details=ev.details)
            self.events[-1] = ev
            return out if told else out + self._tell(ev)
        self.events.append(ev)
        return out + self._tell(ev)

    def _event(self, sl, phase, laue, det, confirmed=True):
        def name(ph, la):
            return ph if la is None else f"{ph} {la.name}"

        kinds = tuple(dict.fromkeys(k for r in self.bad for k in r["kinds"]))
        return Event(self.bad[0]["frame"], self.frame, kinds, name(self.ref_phase, self.laue), name(phase, laue),
                     det, confirmed=confirmed)

    def _tell(self, ev):
        if not self.notify & set(ev.kinds):
            return []
        if self.on_event:
            self.on_event(ev)
        if self.strict and isinstance(ev, Event):
            raise StructureChanged(str(ev))
        return [ev]

    def close(self):
        """Call at the end of a run: a deviation that ran out of frames is returned as unconfirmed event.
        Frames of an incomplete last slice are not judged."""
        if not self.bad:
            return []
        ev = self._event(*self.last_judged, confirmed=False)
        self.bad = []
        self.events.append(ev)
        return self._tell(ev)

    def _asym(self, sl):
        """Violation of the reference group by the intensities on the reference peaks."""
        if len(self.laue.ops) <= 2:
            return 0.0
        shared = [k for pair, k in sl.channel.items() if sl.judged[k] and pair in self.ref.channel]
        I = np.vstack([sl.ENN / sl.N, sl.E[shared] / sl.size[shared, None]])[:, self.laue.where(sl.hkl)]
        return max(self.laue.asymmetry(W, np.hstack([I, I])) for W in self.laue.ops)

    def _follow(self, sl, phase, laue):
        self.families = Families(sl, laue, self.fork, self.confirm) if phase == "crystal" else None

    def _set(self, sl, phase, laue):
        self.ref, self.ref_phase, self.laue = sl, phase, laue
