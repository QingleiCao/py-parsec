#!/bin/bash
# On an AMD node: how many HIP devices each venv's PaRSEC sees, with the device messages.
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_hip_memory_use=20 PARSEC_MCA_device_hip_verbose=10 PARSEC_MCA_device_verbose=10
rocm-smi --showuse 2>/dev/null | grep -E "GPU use" | tr '\n' ' '; echo
cd /tmp
for v in "$@"; do
  echo "== $v"
  $v/bin/python -c "import py_parsec as p
with p.Context(nb_cores=1) as c: print('HIP devices:', c.nb_devices(p.DEV_HIP)); print(p.build_info()['devices'])" 2>&1 | grep -vE "^\s*$" | tail -12 | cut -c1-200
done
