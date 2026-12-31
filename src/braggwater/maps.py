"""Powder diffractograms over time, binned, for looking at a run afterwards."""
from types import SimpleNamespace

import numpy as np

EDGES = np.linspace(2, 14, 241)


class Map:
    """Heat map of a run: one row per slice, one column per bin of q = |G| (V/N)^(1/3).

    ``map["all"]`` is the pattern of all atoms, each counted the same; ``map["Ni-Al"]`` that of a pair of elements, the
    names as in ``map.channels``.  Patterns between two elements can be negative.  ``map.elastic[name]`` holds only what
    is frozen within a slice, which is what the monitor compares; it is 0 where an element has fewer than 20 atoms.
    Costs 2 kB per slice and channel."""

    def __init__(self, events=(), forks=()):
        self.q = (EDGES[1:] + EDGES[:-1]) / 2
        self.events, self.forks = events, forks                   # the lists of the monitor, which it keeps filling
        self._start, self._distance, self._rows, self._names = [], [], [], {}

    def add(self, sl, distance, names):
        """Append a slice; ``names`` translates element labels."""
        def name(pair):
            return "-".join(str(names.get(x, x)) for x in pair)

        i = np.digitize(sl.q, EDGES) - 1
        ok = (i >= 0) & (i < len(self.q))
        count = np.maximum(np.bincount(i[ok], minlength=len(self.q)), 1)
        row = {}
        for key, T, E in [("all", sl.TNN, sl.ENN), *((name(p), sl.T[k], sl.E[k]) for p, k in sl.channel.items())]:
            row[key] = np.array([np.bincount(i[ok], y[ok], len(self.q)) / count for y in (T, E)], np.float32)
        self._names.update(dict.fromkeys(row))
        self._start.append(sl.start)
        self._distance.append(distance)
        self._rows.append(row)

    @property
    def channels(self):
        return list(self._names)

    @property
    def frame(self):
        """First frame of every slice."""
        return np.array(self._start, int)

    @property
    def distance(self):
        return np.array(self._distance, float)

    def _stack(self, name, part):
        if name not in self._names:
            raise KeyError(f"no channel {name!r}, there are {self.channels}")
        none = np.zeros((2, len(self.q)), np.float32)             # before an element appeared
        return np.array([r.get(name, none)[part] for r in self._rows])

    def __getitem__(self, name):
        return self._stack(name, 0)

    @property
    def elastic(self):
        return {n: self._stack(n, 1) for n in self._names}

    def __len__(self):
        return len(self._rows)

    def save(self, path):
        """Write everything to one .npz file; read it with Map.load or with numpy alone."""
        np.savez_compressed(
            path, q=self.q, frame=self.frame, distance=self.distance, channels=np.array(self.channels, str),
            total=np.array([self[n] for n in self.channels]), elastic=np.array(list(self.elastic.values())),
            event_frame=np.array([e.frame for e in self.events], int),
            event_kinds=np.array(["+".join(e.kinds) for e in self.events], str),
            fork_frame=np.array([f.frame for f in self.forks], int), fork_q=np.array([f.q for f in self.forks], float))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            d = dict(f)
        m = cls([SimpleNamespace(frame=int(i), kinds=tuple(str(k).split("+"))) for i, k in zip(d["event_frame"], d["event_kinds"])],
                [SimpleNamespace(frame=int(i), q=float(q)) for i, q in zip(d["fork_frame"], d["fork_q"])])
        names = [str(n) for n in d["channels"]]
        m.q, m._start, m._distance, m._names = d["q"], list(d["frame"]), list(d["distance"]), dict.fromkeys(names)
        m._rows = [{n: np.array([d["total"][c, i], d["elastic"][c, i]]) for c, n in enumerate(names)} for i in range(len(m._start))]
        return m

    def plot(self, path=None, channels=None, elastic=False):
        """Draw the maps, with events (lines), forks (dots) and the distance from the reference.  Needs matplotlib.

        Returns the figure, or writes it to ``path``.  Intensities are compressed (power 0.4) so that weak peaks show."""
        from matplotlib.figure import Figure

        if not len(self):
            raise ValueError("no complete slice yet")
        names = [channels] if isinstance(channels, str) else list(channels or self.channels)
        fig = Figure(figsize=(9, 2.6 * len(names) + 1.4), layout="constrained")
        axes = fig.subplots(len(names) + 1, 1, sharex=True, squeeze=False, height_ratios=[2.6] * len(names) + [1.2])[:, 0]
        frame = self.frame
        end = frame[-1] + (frame[-1] - frame[-2] if len(frame) > 1 else 1)
        for ax, n in zip(axes, names):
            y = self.elastic[n] if elastic else self[n]
            y = np.sign(y) * np.abs(y) ** .4
            top = max(np.percentile(np.abs(y), 99.5), 1e-9)
            signed = y.min() < -.3 * top                          # only where two elements scatter in opposite phase
            ax.pcolormesh(np.append(frame, end), np.append(self.q, 2 * self.q[-1] - self.q[-2]), y.T, rasterized=True,
                          cmap="RdBu_r" if signed else "Blues", vmin=-top if signed else 0, vmax=top)
            ax.set(ylabel="|q| (V/N)$^{1/3}$", title="all atoms" if n == "all" else n)
            ax.plot([f.frame for f in self.forks], [f.q for f in self.forks], ".", color="tab:orange", ms=5)
        axes[-1].plot(frame, self.distance, color="tab:blue")
        axes[-1].set(ylabel="distance", xlabel="frame", ylim=(0, max(.1, 1.05 * self.distance.max())), xlim=(frame[0], end))
        for ax in axes:
            for e in self.events:
                ax.axvline(e.frame, color="k", lw=1, ls="--")
        for e in self.events:
            axes[0].annotate("+".join(e.kinds), (e.frame, 1), (3, -10), xycoords=("data", "axes fraction"),
                             textcoords="offset points", fontsize=8)
        if path is not None:
            fig.savefig(path, dpi=150)
        return fig
