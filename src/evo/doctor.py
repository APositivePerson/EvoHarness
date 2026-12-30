from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import mujoco as mj
import numpy as np
import sys

XML = Path(__file__).parent / "sim/hall.xml"
SIG = mj.mjtState.mjSTATE_INTEGRATION


def state(m, d):
    s = np.empty(mj.mj_stateSize(m, SIG))
    mj.mj_getState(m, d, s, SIG)
    return s


def doctor():
    print(sys.version.split()[0], mj.mj_versionString())
    for p in "mujoco mujoco-core mujoco-studio mujoco-studio-wasm glfw PyOpenGL websockets numpy torch matplotlib pytest PyYAML".split():
        try:
            print(p + "==" + version(p))
        except PackageNotFoundError:
            print(p, "missing")
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    d.ctrl[:] = 9
    mj.mj_step(m, d, nstep=100)
    s = state(m, d)
    e = mj.MjData(m)
    mj.mj_setState(m, e, s, SIG)
    print(d.time, d.qpos, len(s), np.max(abs(state(m, e) - s)))
