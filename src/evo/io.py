import json
import hashlib
import uuid
from pathlib import Path
from importlib.metadata import version


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text())


def create(name, cfg, seed):
    path = Path("runs") / (name + "-" + uuid.uuid4().hex[:8])
    path.mkdir(parents=True)
    files = [p for p in Path("evo").rglob("*") if p.suffix in (".py", ".xml")] + [
        Path("docs/protocol.md")
    ]
    save(
        path / "manifest.json",
        dict(
            config=cfg,
            seed=seed,
            split="development",
            hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            packages={
                p: version(p) for p in ["torch", "numpy", "mujoco-core", "matplotlib"]
            },
        ),
    )
    return path
