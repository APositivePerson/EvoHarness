#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
mode=${1:-cpu}
case "$mode" in
 cpu) base=pilot; run=${RUN:-pilot-fit};;
 cuda) base=formal20; run=${RUN:-gpu01};;
 *) echo 'usage: bash rsi33/run.sh cpu|cuda'; exit 2;;
esac
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ && "$run" != formal20 && "$run" != pilot && "$run" != roots20 ]]
roots=runs/rsi33/$base
out=runs/rsi33/$run
mkdir -p "$out" "$roots"
exec 9>"$roots/job.lock"
flock -n 9
python - "$mode" "$out" <<'PY'
from rsi33.core import *
import shutil,mujoco
mode,out=sys.argv[1:]
assert __debug__ and int(os.environ['WORKERS'])>0
if mode=='cuda':
    assert t.cuda.is_available(),'CUDA unavailable. Activate the local PyTorch CUDA environment.'
    print(t.cuda.get_device_name(),t.cuda.mem_get_info())
print('free disk GiB',shutil.disk_usage(out).free/2**30)
files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('.').glob('rsi*/**/*.py'))}
seal(Path(out)/'inputs.json',dict(mode=mode,torch=str(t.__version__),mujoco=mujoco.__version__,files=files))
PY
python -u -m rsi33.roots "$roots" "$mode"
for stage in evolve audit report; do
 python -u -m rsi33.$stage "$out" "$roots" "$mode"
done
