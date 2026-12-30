"""Metres, 2.5 Hz, disjoint clips. JRDB ego is explicitly separated."""

from pathlib import Path
import numpy as np
import json
import hashlib
import zipfile
from collections import defaultdict
from .download import root

out = Path("runs/real21")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def windows(points, step):
    data = []
    for t in sorted(points):
        if data and t < data[-1][0] + 20 * step:
            continue
        if all(t + i * step in points for i in range(20)):
            a = np.array([points[t + i * step] for i in range(20)])
            if (
                np.isfinite(a).all()
                and np.linalg.norm(np.diff(a, axis=0), axis=1).max() < 1.6
            ):
                data.append((t, a))
    return data


def save(name, rows):
    if not rows:
        raise ValueError(name)
    rec, id_, frame, x = zip(*rows)
    x = np.stack(x).astype("f")
    assert x.shape == (len(rows), 20, 2) and np.isfinite(x).all()
    np.savez_compressed(
        out / (name + ".npz"), xy=x - x[:, 7:8], seq=rec, agent=id_, start=frame
    )
    print(name, len(rows), len(set(rec)), flush=True)


def thor():
    rows = defaultdict(list)
    files = json.loads((root / "thor.json").read_text())["files"]
    for f in files:
        if not f["key"].endswith("6D.tsv"):
            continue
        p = root / f["key"]
        assert f["checksum"] == "md5:" + hashlib.md5(p.read_bytes()).hexdigest()
        with p.open(encoding="utf-8-sig") as src:
            header = [next(src).strip() for _ in range(11)]
            assert header[3].split()[-1] == "100"
            cols = {
                s[:-2]: i
                for i, s in enumerate(header[-1].split("\t"))
                if s.startswith("Helmet") and s.endswith(" X")
            }
            assert cols
            people = defaultdict(dict)
            for line in src:
                v = line.split("\t")
                t = int(v[0])
                if (t - 1) % 40:
                    continue
                for k, i in cols.items():
                    try:
                        x, y, z = map(float, v[i : i + 3])
                    except ValueError:
                        continue
                    if 700 < z < 2400 and (x or y):
                        people[k][t] = (x / 1000, y / 1000)
            part = ["", "train", "val", "test"][int(p.name[4])]
            for k, pts in people.items():
                rows[part].extend((p.stem, k, t, a) for t, a in windows(pts, 40))
    for part, r in rows.items():
        save("thor_" + part, r)


def magni():
    d = Path("runs/magni-motion")
    index = json.loads((d / "index.json").read_text())
    for key, split in [("train", "train"), ("gain", "val"), ("audit", "test")]:
        p = d / (key + ".npz")
        assert digest(p) == index["hashes"][p.name]
        z = np.load(p)
        save(
            "magni_" + split,
            list(zip(z["recording"], z["body"], z["frame"], z["xy"][:, 4::4])),
        )


def eth():
    rows = []
    for p in sorted(root.glob("*.txt")):
        a = np.loadtxt(p)
        for k in np.unique(a[:, 1]):
            pts = {int(t): (x, y) for t, _, x, y in a[a[:, 1] == k]}
            rows.extend((p.stem, int(k), t, z) for t, z in windows(pts, 10))
    save("ethucy_test", rows)


def jrdb():
    ego = []
    humans = []
    summary = {}
    with (
        zipfile.ZipFile(root / "odometry.zip") as od,
        zipfile.ZipFile(root / "keypoints.zip") as kp,
    ):
        for n in sorted(od.namelist()):
            if not n.startswith("odometry/train/") or not n.endswith(".json"):
                continue
            name = Path(n).stem
            poses = json.loads(od.read(n))["odometry"]
            sk = json.loads(kp.read("labels_3d_keypoints/train/" + name + ".json"))[
                "labels"
            ]
            counts = [
                sum(np.isfinite(a["keypoints"]).all() for a in row)
                for row in sk.values()
            ]
            summary[name] = dict(
                frames=len(counts),
                poses=int(sum(counts)),
                median=float(np.median(counts)),
            )
            pts = {
                int(k.split(".")[0]): (v["position"]["x"], v["position"]["y"])
                for k, v in poses.items()
            }
            ego.extend((name, "robot", t, z) for t, z in windows(pts, 6))
            p = root / "labels_3d" / (name + ".json")
            if not p.exists():
                continue
            tracks = defaultdict(dict)
            for k, row in json.loads(p.read_text())["labels"].items():
                if k not in poses:
                    continue
                q = poses[k]["orientation"]
                c = 1 - 2 * q["z"] ** 2
                s = 2 * q["z"] * q["w"]
                t = int(k.split(".")[0])
                rx, ry = pts[t]
                for a in row:
                    if not a["label_id"].startswith("pedestrian:"):
                        continue
                    x, y = a["box"]["cx"], a["box"]["cy"]
                    tracks[a["label_id"]][t] = (rx + c * x - s * y, ry + s * x + c * y)
            for k, d in tracks.items():
                humans.extend((name, k, t, z) for t, z in windows(d, 6))
    (out / "jrdb-scenes.json").write_text(json.dumps(summary, indent=2))
    save("jrdb_ego_test", ego)
    if humans:
        save("jrdb_human_test", humans)
    else:
        (out / "jrdb_human_test.npz").unlink(missing_ok=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    magni()
    eth()
    jrdb()
    thor()
    for source in ["magni", "thor"]:
        sets = [
            set(np.load(out / f"{source}_{s}.npz")["seq"])
            for s in ("train", "val", "test")
        ]
        assert sum(map(len, sets)) == len(set.union(*sets))
