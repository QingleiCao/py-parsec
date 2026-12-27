# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os

from spack_repo.builtin.build_systems.python import PythonPackage

from spack.package import *


class PyParsec(PythonPackage):
    """Python bindings for PaRSEC, the task-based runtime system: tasks
    inserted from Python (DTD), tiled matrices distributed over MPI
    processes, and their redistribution."""

    homepage = "https://github.com/QingleiCao/py-parsec"
    # PyPI names the project python-parsec, as it refuses py-parsec for being
    # too similar to the unrelated pyparsec; Spack uses the project's name.
    pypi = "python-parsec/python_parsec-0.3.0.tar.gz"
    git = "https://github.com/QingleiCao/py-parsec.git"

    maintainers("QingleiCao")

    license("BSD-3-Clause-Open-MPI")

    version("main", branch="main")
    version("0.3.0", sha256="d6d094d2f63937f3b05f1b35817de8557143bd4dc2d8d5715ff8c1f195f931ec")
    version("0.2.0", sha256="d3c3c316a9ccb44ded54fe5328ec492e53f2be8ebccf204c1fa88dd880868962")
    version("0.1.0", sha256="57fe2a67801c198405b508bb44f1b22df76ceaa2fe4f9220a3aa314e7247bddc")

    depends_on("c", type="build")

    with default_args(type="build"):
        depends_on("py-setuptools@77:")
        depends_on("py-cython@3:")
        depends_on("pkgconfig")

    with default_args(type=("build", "run")):
        depends_on("python@3.10:")
        depends_on("py-numpy@2:")

    # The bindings read PaRSEC structures directly and use interfaces that
    # PaRSEC added on master after its 4.0.2411 release, from 2026-11-07 on.
    # PaRSEC 5.0.2612 has them: require it once Spack's parsec lists it.
    depends_on("parsec@master+shared")
    # The modules include mpi.h; PaRSEC in Spack is always built with MPI.
    depends_on("mpi")

    depends_on("py-pytest@7:", type="test")

    import_modules = ["py_parsec", "py_parsec.runtime", "py_parsec.matrix", "py_parsec.dtd"]

    def setup_build_environment(self, env: EnvironmentModifications) -> None:
        env.set("PARSEC_ROOT", self.spec["parsec"].prefix)
        # Releases after 0.1.0 build a PaRSEC bundled in the sdist when they
        # find none installed: never do that here.
        env.set("PY_PARSEC_BUILD_PARSEC", "0")

    @run_after("install")
    @on_package_attributes(run_tests=True)
    def install_test(self):
        """Run the tests of the sdist, in one process, on the installed package."""
        pythonpath = [python_platlib] + [p for p in [os.environ.get("PYTHONPATH")] if p]
        with working_dir("spack-test", create=True):
            python(
                "-m",
                "pytest",
                "-q",
                join_path(self.stage.source_path, "tests"),
                extra_env={"PYTHONPATH": os.pathsep.join(pythonpath)},
            )
