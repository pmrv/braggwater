"""Command line: ``braggwater TRAJECTORY`` for any file that ASE can read."""
import argparse
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .monitor import KINDS, Monitor


@contextmanager
def unpacked(name):
    """The file itself, or an unpacked copy: ASE would unpack a compressed file again for every frame."""
    path = Path(name)
    if path.suffix not in (".gz", ".xz", ".bz2") or not path.is_file():
        yield name
        return
    from ase.io.formats import open_with_compression

    with tempfile.TemporaryDirectory() as d:
        plain = Path(d) / path.stem
        with open_with_compression(str(path), "rb") as src, plain.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        yield str(plain)


def main(argv=None):
    a = argparse.ArgumentParser(prog="braggwater", description="Report structural discontinuities in a trajectory.")
    a.add_argument("trajectory", help="file readable by ase.io.iread")
    a.add_argument("--frames", type=int, default=30, help="frames per slice; span at least 2 ps (default 30)")
    a.add_argument("--index", default=":", help="ASE slice of the frames to read (default all)")
    a.add_argument("--strict", action="store_true", help="exit with status 1 if an event was reported, forks aside "
                   "(2 if the file is damaged or too short to tell)")
    a.add_argument("--notify", metavar="KIND", nargs="+", choices=KINDS, help=f"report only these: {' '.join(KINDS)} (default all)")
    a.add_argument("--map", metavar="FILE", help="write the diffractograms over time: data to .npz, else a picture")
    o = a.parse_args(argv)
    if o.frames < 6:
        a.error("--frames must be at least 6")
    if o.map and not Path(o.map).absolute().parent.is_dir():
        a.error(f"no directory for {o.map}")
    try:
        from ase.io import iread
    except ImportError:
        sys.exit("reading trajectories needs ASE: install braggwater[ase]")
    mon, heard, failed = Monitor(frames=o.frames, notify=o.notify), 0, False
    try:
        with unpacked(o.trajectory) as name:
            for atoms in iread(name, o.index):
                for event in mon.update(atoms):
                    print(event, flush=True)
                    heard += event.kinds != ("fork",)
    except Exception as e:  # noqa: BLE001    a run that was killed leaves a cut file; judge what can be read
        print(f"stopped after {mon.frame} frames: {type(e).__name__}: {e}", file=sys.stderr)
        failed = True
    for event in mon.close():
        print(event)
        heard += 1
    if o.map and len(mon.map):
        (mon.map.save if o.map.endswith(".npz") else mon.map.plot)(o.map)
    print(f"{mon.frame} frames, {len(mon.history)} slices, {len(mon.events)} events, {len(mon.forks)} forks")
    if len(mon.history) < 2 and not failed:
        print("too short: nothing was compared, use fewer --frames", file=sys.stderr)
    if o.strict and heard:
        return 1
    return 2 if failed or len(mon.history) < 2 else 0


if __name__ == "__main__":
    sys.exit(main())
