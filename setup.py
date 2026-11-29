# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
"""Build script of the extension modules of py-parsec.

The modules are built against an installed PaRSEC (``PARSEC_ROOT``,
``PARSEC_INCLUDE_DIRS`` and ``PARSEC_LIBRARY_DIRS``, or ``pkg-config parsec``),
or else against the PaRSEC bundled in ``third_party/parsec``, which is then
built with CMake and shipped inside the package: see
``build_support/parsec_bundle.py`` for the settings.

``CC`` selects the C compiler. The modules link ``libparsec`` with a run path
to its directory. The bindings read some PaRSEC structures directly, so the
modules are rebuilt whenever the PaRSEC they are built against changes, and
they refuse to load with another PaRSEC build (see ``py_parsec.build_info``).
"""

import hashlib
import os
import platform
import shutil
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist

HERE = Path(__file__).resolve().parent
PACKAGE = Path("src") / "py_parsec"
sys.path.insert(0, str(HERE / "build_support"))

import parsec_bundle  # noqa: E402

# A universal2 Python on macOS compiles the modules for arm64 and x86_64, while
# libparsec, bundled or installed, is built for this machine only: the other
# half of each module would not link it. setuptools reads ARCHFLAGS when it
# sets up the compiler; set ARCHFLAGS yourself to build otherwise.
if sys.platform == "darwin" and "ARCHFLAGS" not in os.environ:
    os.environ["ARCHFLAGS"] = f"-arch {platform.machine()}"


def _stamp(parsec):
    """A file whose content identifies the PaRSEC build; rewritten only when
    that changes, so that setuptools recompiles the modules that depend on it."""
    h = hashlib.sha256()
    for item in parsec.include_dirs + parsec.library_dirs + parsec.cflags + [parsec.origin]:
        h.update(item.encode() + b"\0")
    for d in parsec.include_dirs:
        configs = [Path(d) / "parsec" / name for name in ("parsec_config.h", "parsec_options.h")]
        if configs[0].is_file():
            for config in configs:
                if config.is_file():
                    h.update(config.read_bytes())
            break
    stamp = HERE / "build" / "parsec-build.stamp"
    content = h.hexdigest() + "\n"
    if not stamp.is_file() or stamp.read_text() != content:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(content)
    return str(stamp)


class BuildExt(build_ext):
    """Locate PaRSEC, or build the bundled one, and cythonize only when the
    extension modules are built, so that making an sdist needs neither."""

    def build_extensions(self):
        import numpy
        from Cython.Build import cythonize

        kind, parsec = parsec_bundle.choose()
        work = Path(self.build_temp).resolve() / "parsec"
        if kind == "bundled":
            parsec = parsec_bundle.build_bundled(work)
        parsec_bundle.log(f"building against the {'bundled' if parsec.bundled else 'installed'} "
                          f"PaRSEC ({parsec.origin}): include {parsec.include_dirs}, "
                          f"lib {parsec.library_dirs}")
        package_dir = Path(self.get_ext_fullpath("py_parsec.runtime")).parent
        parsec_bundle.install_into(parsec, package_dir, work)
        self._parsec_dir = package_dir / "_parsec"

        stamp = _stamp(parsec)
        for ext in self.extensions:
            ext.include_dirs = [str(PACKAGE), numpy.get_include()] + parsec.include_dirs
            ext.library_dirs = parsec.library_dirs
            ext.extra_compile_args = parsec.cflags
            if parsec.bundled:
                ext.runtime_library_dirs = []
                ext.extra_link_args = parsec_bundle.rpath_args()
                ext.define_macros = ext.define_macros + [("PYPARSEC_BUNDLED", "1")]
            else:
                ext.runtime_library_dirs = parsec.library_dirs
            ext.depends = [str(PACKAGE / "pyparsec.h"), stamp]
        # Keep the Extension objects setuptools has prepared; take the C
        # sources of the cythonized copies.
        sources = {ext.name: ext.sources for ext in cythonize(
            self.extensions,
            include_path=["src"],
            compiler_directives={"language_level": 3, "embedsignature": True},
        )}
        for ext in self.extensions:
            ext.sources = sources[ext.name]
        super().build_extensions()

    def copy_extensions_to_source(self):
        """--inplace builds in build/ and copies the modules to the source tree:
        copy the bundled PaRSEC along, or remove one an earlier build left."""
        super().copy_extensions_to_source()
        build_py = self.get_finalized_command("build_py")
        target = Path(build_py.get_package_dir("py_parsec")) / "_parsec"
        shutil.rmtree(target, ignore_errors=True)
        built = getattr(self, "_parsec_dir", None)
        if built is not None and built.is_dir():
            shutil.copytree(built, target)


class Sdist(sdist):
    """Refuse to make an sdist without the bundled PaRSEC source, and record its
    commit in the sdist, which has no git metadata for it."""

    def run(self):
        if not (parsec_bundle.SOURCE / "CMakeLists.txt").is_file():
            raise SystemExit("py-parsec: the bundled PaRSEC source is missing; run "
                             "'git submodule update --init' before making an sdist.")
        super().run()

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        commit = parsec_bundle.bundled_commit()
        if not commit:
            raise SystemExit("py-parsec: cannot read the commit of the bundled PaRSEC.")
        target = Path(base_dir) / parsec_bundle.COMMIT_FILE.relative_to(HERE)
        target.unlink(missing_ok=True)  # may be a hard link to the source tree
        target.write_text(f"{commit[0]} {commit[1]}\n")


setup(
    ext_modules=[
        Extension(f"py_parsec.{name}", [str(PACKAGE / f"{name}.pyx")],
                  libraries=["parsec"],
                  define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")])
        for name in ("runtime", "matrix", "dtd")
    ],
    cmdclass={"build_ext": BuildExt, "sdist": Sdist},
)
