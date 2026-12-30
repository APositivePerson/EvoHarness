"""Check real windows before copying to the frozen loader's working directory."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
EXPECTED = json.loads((DATA / "windows.json").read_text())


def install(name, path):
    shape, digest = EXPECTED[name]
    x = np.load(path, allow_pickle=False)["xy"]
    if x.dtype != np.float32 or list(x.shape) != shape or hashlib.sha256(x.tobytes()).hexdigest() != digest:
        raise ValueError(f"Input mismatch for {name}. Check the release, row order and sampling.")
    target = Path("runs/real21")
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / f"{name}.npz", xy=x)
    print("windows verified", name, shape, digest[:12])


def magni():
    for name in ("magni_train", "magni_test"):
        install(name, DATA / f"{name}.npz")


def eth(raw):
    from rsi21.prepare import windows
    clips = []
    for f in ("biwi_eth", "biwi_hotel", "crowds_zara01", "crowds_zara02", "students001", "students003"):
        a = np.loadtxt(raw / (f + ".txt"))
        for k in np.unique(a[:, 1]):
            points = {int(t): (x, y) for t, _, x, y in a[a[:, 1] == k]}
            clips.extend(z for _, z in windows(points, 10))
    xy = np.stack(clips).astype("f")
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, xy=xy-xy[:, 7:8])
    buf.seek(0)
    install("ethucy_test", buf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--raw", type=Path)
    inputs.add_argument("--npz", type=Path)
    args = parser.parse_args()
    magni()
    if args.raw:
        eth(args.raw)
    elif args.npz:
        install("ethucy_test", args.npz)
    else:
        install("ethucy_test", "runs/real21/ethucy_test.npz")
