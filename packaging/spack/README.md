# Spack package for py-parsec

`spack_repo/py_parsec` is a Spack package repository holding one recipe,
`py-parsec` (the project's name; on PyPI it is `python-parsec`). It builds
py-parsec against Spack's own PaRSEC and MPI, which is the way to install it
on a cluster whose MPI and GPU stack Spack already manages. The recipe needs
Spack 1.0 or later (repository API v2.0).

## Installing

Register the repository, then install:

```bash
spack repo add /path/to/py-parsec/packaging/spack/spack_repo/py_parsec
spack install py-parsec
spack load py-parsec
python -c "import py_parsec; print(py_parsec.build_info())"
```

Or, in a Spack environment, add it to `spack.yaml`:

```yaml
spack:
  repos:
    py_parsec: /path/to/py-parsec/packaging/spack/spack_repo/py_parsec
  specs:
  - py-parsec ^parsec+cuda cuda_arch=80
```

The versions are `0.3.0`, `0.2.0` and `0.1.0`, built from the PyPI sdists, and
`main`, built from the git repository.

## Choosing PaRSEC, MPI and the GPUs

py-parsec has no variants of its own: the features come from the PaRSEC it is
built against, so choose them on the `parsec` dependency.

* GPUs: Spack's `parsec` builds with CUDA by default (`+cuda`); give the GPU
  architecture (`^parsec+cuda cuda_arch=80`), or build without CUDA
  (`^parsec~cuda`). A CUDA build links the CUDA driver library, so the nodes
  that import it need the NVIDIA driver.
* MPI: Spack's `parsec` is always built with MPI, and py-parsec uses the same
  MPI. Pick the implementation as usual (`^openmpi`, `^mpich`), or reuse the
  site's MPI declared as an external or installed in an upstream Spack.
* PaRSEC version: the bindings need PaRSEC 5.0.2612, or `master` from
  2026-11-07 on. Spack's `parsec` package does not list release 5.0.2612
  yet, so the recipe depends on `parsec@master`. Spack resolves it to the
  newest commit when it concretizes. To use a given commit or tag, for
  instance the release, write `^parsec@git.parsec-5.0.2612=master`.
* With CUDA, PaRSEC from 2026-12-03 on, release 5.0.2612 included, does not
  build under Spack: Spack builds PaRSEC's tests, and some CUDA tests need a
  CUDA compiler, which Spack does not provide (QingleiCao/parsec#69). Until
  that is fixed in PaRSEC, use the commit py-parsec 0.2.0 bundles,
  `^parsec@git.f81532dbed9f0480cf18f8a96321e6cac7da06e3=master+cuda`; with it,
  CUDA 12.8 or 12.9 need GCC 13 or older. Without CUDA, `master` builds.
  That commit can give wrong values without an error: a GPU can keep using its
  old copy of a tile after a task on another process wrote the tile (fixed by
  ICLDisco/parsec#953). For GPU programs that run on several processes, use
  `pip install python-parsec`, whose bundled PaRSEC has the fix. On one process
  too, a flush brings home a tile that a GPU wrote only if the last task that
  wrote it has `PUSHOUT`.

PaRSEC's CUDA device reserves 95% of the memory of every GPU it uses when a
context starts. On a shared node, lower it with
`PARSEC_MCA_device_cuda_memory_use` (a percentage).

## Testing

`spack install --test=root py-parsec` runs the sdist's tests in one
process after the install, and `spack test run py-parsec` checks that
the installed modules import. (In the Spack 1.2 development version, the
import check that `--test=root` adds fails for every Python package, because
the package being installed is not on `PYTHONPATH` yet; `spack test run` is
not affected.) To run the tests on several MPI processes, load the package
together with pytest and use the tests of a py-parsec source tree:

```bash
spack load py-parsec py-pytest
PY_PARSEC_TEST_CORES=1 mpiexec -n 2 python -m pytest -q tests
```

## Adding a release

When a new version is on PyPI, add it to the recipe with its checksum:

```bash
spack checksum py-parsec <version>
```

Releases after 0.1.0 can build a PaRSEC bundled in the sdist when they find
none installed. The recipe sets `PY_PARSEC_BUILD_PARSEC=0`, so those releases
fail rather than build it, and always use Spack's PaRSEC.

To offer the recipe to Spack itself, copy
`spack_repo/py_parsec/packages/py_parsec/package.py` to
`repos/spack_repo/builtin/packages/py_parsec/package.py` in
[spack/spack-packages](https://github.com/spack/spack-packages).
