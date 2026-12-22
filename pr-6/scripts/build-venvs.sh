#!/bin/bash
# build-venvs.sh COMMIT...: for each PaRSEC commit, venv-COMMIT with the same py-parsec sdist
# built against install-COMMIT (bundled fallback forbidden), and c_overhead-COMMIT.
P=$HOME/py-parsec-deps/perf; SDIST=$(ls $HOME/py-parsec-deps/bump2/dist/python_parsec-*.tar.gz)
PY=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/python-3.11.9-zyhpao7nopttin6ukrn3jloxvjdcjzpk/bin/python3.11
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
cd /tmp
for C in "$@"; do
  I=$P/install-$C; V=$P/venv-$C
  if [ -e "$V" ]; then echo "$C: $V exists"; continue; fi
  $PY -m venv $V && $V/bin/pip install -q --upgrade pip > /dev/null
  PARSEC_ROOT=$I PY_PARSEC_BUILD_PARSEC=0 $V/bin/pip install --no-cache-dir "python-parsec[test] @ file://$SDIST" \
    > $P/logs/venv-$C.log 2>&1 || { echo "$C: pip failed"; tail -5 $P/logs/venv-$C.log; continue; }
  mpicc -O2 $HOME/py-parsec/benchmarks/c_overhead.c $(PKG_CONFIG_PATH=$I/lib/pkgconfig pkg-config --cflags --libs parsec) \
    -lm -Wl,-rpath,$I/lib -o $P/c_overhead-$C || { echo "$C: c_overhead failed"; continue; }
  echo "$C: $($V/bin/python -I -c "import py_parsec as p; i = p.build_info(); print(i['git_hash'], 'bundled', i['bundled'], 'mpi', i['mpi'], 'cuda', i['cuda'])") c_overhead -> $(ldd $P/c_overhead-$C | grep -o "$I/lib/libparsec[^ ]*")"
done
