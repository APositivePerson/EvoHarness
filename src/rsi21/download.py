from pathlib import Path
import hashlib
import json
import subprocess
import concurrent.futures

root = Path("../real21")
root.mkdir(exist_ok=True)


def get(url, p):
    subprocess.run(
        ["curl", "-fLsS", "--retry", "2", "--max-time", "180", url, "-o", str(p)],
        check=True,
    )


def fetch(f):
    p = root / f["key"]

    def valid(x):
        return (
            x.exists()
            and x.stat().st_size == f["size"]
            and "md5:" + hashlib.md5(x.read_bytes()).hexdigest() == f["checksum"]
        )

    if not valid(p):
        tmp = p.with_suffix(".part")
        for url in [
            f["links"]["self"],
            "https://zenodo.org/records/3382145/files/" + p.name + "?download=1",
            "https://zenodo.org/records/3382145/files/" + p.name,
        ]:
            try:
                get(url, tmp)
            except subprocess.CalledProcessError:
                continue
            if valid(tmp):
                tmp.replace(p)
                break
    print(p, valid(p), flush=True)
    return valid(p)


if __name__ == "__main__":
    p = root / "thor.json"
    if not p.exists():
        get("https://zenodo.org/api/records/3382145", p)
    files = [
        a for a in json.loads(p.read_text())["files"] if a["key"].endswith("6D.tsv")
    ]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        assert len(files) == 13 and all(list(pool.map(fetch, files)))
if __name__ == "__main__":
    for f in ["odometry", "keypoints"]:
        p = root / (f + ".zip")
        if not p.exists():
            get(
                "https://storage.googleapis.com/gresearch/human_scene_transformer/"
                + p.name,
                p,
            )
    for f in [
        "eth/test/biwi_eth",
        "hotel/test/biwi_hotel",
        "zara1/test/crowds_zara01",
        "zara2/test/crowds_zara02",
        "univ/test/students001",
        "univ/test/students003",
    ]:
        p = root / (Path(f).name + ".txt")
        if not p.exists():
            get(
                "https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/experiments/pedestrians/raw/"
                + f
                + ".txt",
                p,
            )
