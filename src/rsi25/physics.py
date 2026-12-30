from .world import episode
import numpy as np
import sqlite3
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from rsi23.language import ROOT


def measure(job):
    i, j, p = job
    runs = [episode(i, j, p, m) for m in ("normal", "off")]
    raw = np.array([r[1] for r in runs])
    ok = raw[:, 0] == 0
    u = (
        float(ok.all())
        + 0.12 * ok.mean()
        - 0.2 * (raw[:, 0] == 1).mean()
        - 0.05 * np.where(ok, raw[:, 1], 360).mean() / 360
    )
    record = dict(
        u=float(u),
        J=int(ok.all()),
        ends=raw[:, 0].astype(int).tolist(),
        ticks=raw[:, 1].astype(int).tolist(),
    )
    if j == 0:
        record["x"] = np.stack([r[0] for r in runs]).reshape(72, 11).tolist()
    return record


class Bank:
    def __init__(self, path, workers):
        self.db = sqlite3.connect(path / "physics.db")
        self.db.execute(
            "create table if not exists outcomes (k text primary key,v text)"
        )
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        self.calls = 0

    def get(self, jobs):
        jobs = list(jobs)
        self.calls += len(jobs) * 2
        keys = [json.dumps(job) for job in jobs]
        items = {}
        missing = {}
        for k, job in zip(keys, jobs):
            i, j, p = job
            if i >= 512 and j >= 3 and not getattr(self, "sealed", False):
                raise ValueError("Query before seal")
            if j == 0 and p != ROOT:
                raise ValueError("Unexpected diagnosis")
            data = self.db.execute("select v from outcomes where k=?", (k,)).fetchone()
            if data:
                items[k] = json.loads(data[0])
            else:
                missing[k] = job
        for k, v in zip(missing, self.pool.map(measure, missing.values())):
            self.db.execute("insert into outcomes values (?,?)", (k, json.dumps(v)))
            items[k] = v
        self.db.commit()
        return [items[k] for k in keys]

    def close(self):
        self.pool.shutdown()
        self.db.close()
