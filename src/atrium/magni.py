"""THÖR-MAGNI 1.1. Keep measured coordinates separate from simulated labels."""

import argparse
import csv
import hashlib
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from evo.io import save

ARCHIVE = Path("../THOR-MAGNI-1.1/THOR_MAGNI.zip")
MD5 = "b24a07481db6530afb8ecc4d62f7ee15"
PARTS = ("train", "gain", "audit", "audit_gain")


def partition(recording):
    day, _, run = recording.split("_")
    if day in ("120522", "130522", "170522"):
        return "train"
    if day == "180522":
        return "gain"
    if day == "300922":
        return "audit_gain" if run == "R4" else "audit"
    raise ValueError(recording)


def windows(xy):
    """Disjoint 81-position windows at 10 Hz. Never interpolate through gaps."""
    finite = np.isfinite(xy).all(axis=1)
    good = (
        finite[1:] & finite[:-1] & (np.linalg.norm(np.diff(xy, axis=0), axis=1) <= 0.30)
    )
    for start, end in zip(
        np.r_[0, np.flatnonzero(~good) + 1], np.r_[np.flatnonzero(~good) + 1, len(xy)]
    ):
        for t in range(start, end - 80, 81):
            yield int(t), xy[t : t + 81]


def read_csv(args):
    archive, path = args
    with zipfile.ZipFile(archive) as z, z.open(path) as stream:
        reader = csv.reader(io.TextIOWrapper(stream, encoding="utf8"))
        meta = {row[0]: row[1:] for row in (next(reader) for _ in range(16))}
        head = next(reader)
        rec = meta["FILE_ID"][0]
        if (
            not path.endswith(rec + ".csv")
            or head[:2] != ["Frame", "Time"]
            or meta["MODALITIES_UNITS_SPECIFIED"][:3] != ["s", "mm", "mm"]
        ):
            raise ValueError(path)
        bodies = {
            n: r
            for n, r in zip(meta["BODY_NAMES"], meta["BODY_ROLES"])
            if n.startswith("Helmet_")
        }
        indices = [
            head.index(f"{name} Centroid_{ax}") for name in bodies for ax in "XY"
        ]
        n = int(meta["N_FRAMES_QTM"][0])
        samples = np.full((n // 10, len(bodies), 2), np.nan)
        count = 0
        duplicates = 0
        previous = None
        for row in reader:
            if not row or not row[0].isdigit():
                continue
            if int(row[0]) == count:
                if previous != [row[i] for i in indices]:
                    raise ValueError((path, count, "conflicting centroid"))
                duplicates += 1
                continue
            previous = [row[i] for i in indices]
            count += 1
            if int(row[0]) != count or abs(float(row[1]) - count / 100) > 1e-5:
                raise ValueError((path, count, row[:2]))
            if count % 10 == 0:
                samples[count // 10 - 1] = (
                    np.array(
                        [
                            float(row[i]) if row[i] not in ("", "N/A") else np.nan
                            for i in indices
                        ]
                    ).reshape(-1, 2)
                    / 1000
                )
        if count != n:
            raise ValueError((path, n, count))
    clips = []
    for i, (name, role) in enumerate(bodies.items()):
        for t, xy in windows(samples[:, i]):
            clips.append((rec, name, role, (t + 1) * 10, xy))
    return dict(
        recording=rec,
        file=path,
        part=partition(rec),
        qtm_frames=n,
        duplicates=duplicates,
        tracks=len(bodies),
        clips=len(clips),
    ), clips


def extract(archive, root, workers):
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "md5").hexdigest() != MD5:
            raise ValueError("Expected the original THÖR-MAGNI 1.1 archive")
    with zipfile.ZipFile(archive) as z:
        files = sorted(
            f for f in z.namelist() if "/CSVs_Scenarios/" in f and f.endswith(".csv")
        )
    if len(files) != 52:
        raise ValueError("incomplete archive")
    root.mkdir(exist_ok=False, parents=True)
    info = []
    data = {part: [] for part in PARTS}
    with ProcessPoolExecutor(workers) as pool:
        for row, clips in pool.map(read_csv, [(archive, f) for f in files]):
            info.append(row)
            data[row["part"]].extend(clips)
            print(row["recording"], row["part"], len(clips), flush=True)
    hashes = {}
    for part, clips in data.items():
        rec, name, role, frame, xy = map(np.asarray, zip(*clips))
        # 0.4 s chords reduce head jitter. Retain original coordinates in metres.
        speed = np.linalg.norm(np.diff(xy[:, ::4], axis=1), axis=-1) / 0.4
        file = root / (part + ".npz")
        np.savez_compressed(
            file, recording=rec, body=name, role=role, frame=frame, xy=xy, speed=speed
        )
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    summary = dict(
        doi="10.5281/zenodo.10554472",
        license="CC BY 4.0",
        md5=MD5,
        attribution="Tim Schreiter, Tiago Rodrigues de Almeida, Yufei Zhu, Eduardo Gutierrez Maestro, Andrey Rudenko",
        units="xy metres, frame at 100 Hz, xy sampled at 10 Hz, speed m/s per 0.4 s",
        clips={k: len(v) for k, v in data.items()},
        hashes=hashes,
        records=info,
        extractor=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    save(root / "index.json", summary)
    print(summary["clips"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    extract(args.archive, args.root, args.workers)
