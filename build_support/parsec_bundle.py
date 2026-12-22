# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
"""Find the PaRSEC that py-parsec is built against, or build the bundled one.

Used by ``setup.py`` to build the extension modules, and by the build backend
to ask for CMake only when the bundled PaRSEC has to be built.

PaRSEC comes from, in order:

* the copy in ``third_party/parsec`` when ``PY_PARSEC_BUILD_PARSEC=1``;
* an installed PaRSEC: ``PARSEC_INCLUDE_DIRS`` and ``PARSEC_LIBRARY_DIRS``
  (``os.pathsep``-separated lists), or ``pkg-config parsec``, looking first in
  ``$PARSEC_ROOT/lib*/pkgconfig`` when ``PARSEC_ROOT`` is set;
* otherwise, unless ``PY_PARSEC_BUILD_PARSEC=0``, the copy in
  ``third_party/parsec``, built with CMake and shipped inside the package.

The bundled build enables MPI, CUDA, HIP and Level Zero when it finds them.
``PY_PARSEC_MPI``, ``PY_PARSEC_CUDA``, ``PY_PARSEC_HIP`` and
``PY_PARSEC_LEVEL_ZERO`` override that: ``on`` requires the feature (the
build fails without it), ``off`` leaves it out, ``auto`` is the default.
``PARSEC_CMAKE_ARGS`` adds arguments to PaRSEC's CMake configuration, after
those set here, so they take precedence.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "third_party" / "parsec"
# Written into the sdist, which has no git metadata for the bundled PaRSEC.
COMMIT_FILE = ROOT / "third_party" / "parsec-commit.txt"
CMAKE_MIN = (3, 21)

# feature: (environment variable, PaRSEC CMake option, macro of parsec_options.h)
FEATURES = {
    "mpi": ("PY_PARSEC_MPI", "PARSEC_DIST_WITH_MPI", "PARSEC_HAVE_MPI"),
    "cuda": ("PY_PARSEC_CUDA", "PARSEC_GPU_WITH_CUDA", "PARSEC_HAVE_DEV_CUDA_SUPPORT"),
    "hip": ("PY_PARSEC_HIP", "PARSEC_GPU_WITH_HIP", "PARSEC_HAVE_DEV_HIP_SUPPORT"),
    "level_zero": ("PY_PARSEC_LEVEL_ZERO", "PARSEC_GPU_WITH_LEVEL_ZERO",
                   "PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT"),
}
NAMES = {"mpi": "MPI", "cuda": "CUDA", "hip": "HIP", "level_zero": "Level Zero"}

_ON = {"1", "on", "yes", "true"}
_OFF = {"0", "off", "no", "false"}


def log(message):
    print(f"py-parsec: {message}", flush=True)


def split_paths(value):
    return [p for p in (value or "").split(os.pathsep) if p]


def setting(name):
    """auto, on or off, from the environment variable ``name``."""
    raw = os.environ.get(name, "")
    value = raw.strip().lower() or "auto"
    if value in _ON:
        return "on"
    if value in _OFF:
        return "off"
    if value == "auto":
        return "auto"
    raise SystemExit(f"py-parsec: {name}={raw!r}: use auto, on or off")


@dataclass
class PaRSEC:
    """The PaRSEC the extension modules are built against."""
    include_dirs: list
    library_dirs: list
    cflags: list
    origin: str                    # where it was found, for messages
    bundled: bool = False
    prefix: Path = None            # bundled: where the build installed it
    libdir: Path = None            # bundled: the directory holding libparsec
    features: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# An installed PaRSEC
# ---------------------------------------------------------------------------

def pkg_config(pkgconfig_dirs=()):
    """Include directories, library directories and other C flags of
    ``pkg-config parsec``; raises OSError or CalledProcessError."""
    env = dict(os.environ)
    if pkgconfig_dirs:
        env["PKG_CONFIG_PATH"] = os.pathsep.join(
            [str(d) for d in pkgconfig_dirs] + split_paths(env.get("PKG_CONFIG_PATH")))

    def query(*options):
        return subprocess.run(["pkg-config", *options, "parsec"], env=env, check=True,
                              capture_output=True, text=True).stdout

    cflags = shlex.split(query("--cflags"))
    libdir = query("--variable=libdir").strip()
    return ([f[2:] for f in cflags if f.startswith("-I")], [libdir],
            [f for f in cflags if not f.startswith("-I")])


def find_installed():
    """The installed PaRSEC, or None when none is found. Raises SystemExit when
    the environment names one that cannot be used."""
    include_dirs = split_paths(os.environ.get("PARSEC_INCLUDE_DIRS"))
    if include_dirs:
        return PaRSEC(include_dirs, split_paths(os.environ.get("PARSEC_LIBRARY_DIRS")), [],
                      "PARSEC_INCLUDE_DIRS")
    root = os.environ.get("PARSEC_ROOT")
    dirs = [Path(root) / d / "pkgconfig" for d in ("lib", "lib64")] if root else []
    try:
        include_dirs, library_dirs, cflags = pkg_config(dirs)
    except (OSError, subprocess.CalledProcessError) as e:
        if not root:
            return None
        detail = getattr(e, "stderr", "") or str(e)
        raise SystemExit(f"py-parsec: no PaRSEC found under PARSEC_ROOT={root} (the directory "
                         "should hold lib*/pkgconfig/parsec.pc).\n"
                         f"pkg-config: {detail.strip()}") from None
    return PaRSEC(include_dirs, library_dirs, cflags,
                  f"PARSEC_ROOT={root}" if root else "pkg-config")


def choose():
    """('installed', PaRSEC) or ('bundled', None)."""
    mode = setting("PY_PARSEC_BUILD_PARSEC")
    if mode == "on":
        return "bundled", None
    found = find_installed()
    if found:
        return "installed", found
    if mode == "off":
        raise SystemExit("py-parsec: PaRSEC not found, and PY_PARSEC_BUILD_PARSEC=0 forbids "
                         "building the bundled one. Set PARSEC_ROOT to the PaRSEC installation "
                         "prefix (the directory holding lib*/pkgconfig/parsec.pc), or set "
                         "PARSEC_INCLUDE_DIRS and PARSEC_LIBRARY_DIRS.")
    return "bundled", None


# ---------------------------------------------------------------------------
# Build tools
# ---------------------------------------------------------------------------

def _version(text):
    m = re.search(r"(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def find_cmake():
    """A CMake recent enough to configure PaRSEC, or None."""
    cmake = shutil.which("cmake")
    if not cmake:
        return None
    try:
        out = subprocess.run([cmake, "--version"], capture_output=True, text=True).stdout
    except OSError:
        return None
    return cmake if _version(out) >= CMAKE_MIN else None


# Without bison 3 or flex 2.6, PaRSEC takes the parser of its PTG compiler from
# contrib/pregen_flex_bison.tar, which at the bundled commit predates its grammar:
# PTG code built that way ignores the count and displacement of a dependency, and
# gives wrong results (QingleiCao/parsec#71). So the bundled build requires both.
PARSER_TOOLS = (("bison", "BISON_EXECUTABLE", (3, 0)), ("flex", "FLEX_EXECUTABLE", (2, 6)))


def _parser_tools_problem(user_options):
    """(tool, what was found) for the first of bison and flex that is missing or
    too old, None when both will do. PARSEC_CMAKE_ARGS may name them, as CMake would."""
    for name, option, minimum in PARSER_TOOLS:
        exe = user_options.get(option) or shutil.which(name)
        found = (0, 0)
        if exe:
            try:
                found = _version(subprocess.run([exe, "--version"], capture_output=True,
                                                text=True).stdout)
            except OSError:
                pass
        if found < minimum:
            return name, f"{exe}, version {found[0]}.{found[1]}" if exe else "not found"
    return None


def _native_tool():
    return shutil.which("ninja") or shutil.which("make") or shutil.which("gmake")


def build_requirements():
    """The extra packages a build needs: CMake (and Ninja when there is no make)
    from PyPI, only when the bundled PaRSEC is built and they are missing."""
    if choose()[0] != "bundled":
        return []
    needed = []
    if not find_cmake():
        needed.append("cmake>=" + ".".join(map(str, CMAKE_MIN)))
    if not _native_tool():
        needed.append("ninja")
    return needed


# ---------------------------------------------------------------------------
# The bundled PaRSEC
# ---------------------------------------------------------------------------

def _run(command, **kwargs):
    log("$ " + " ".join(shlex.quote(str(c)) for c in command))
    subprocess.run([str(c) for c in command], check=True, **kwargs)


def _without_job_env():
    """The environment without the variables of a Slurm job or a PMIx launch.
    PaRSEC's configuration runs a small MPI program on its own (its MPI and
    hwloc check). Inside a Slurm step, Open MPI attaches such a program to the
    step's PMIx server, which serves only the first one: a second, from another
    build in the same step or after another MPI program, hangs. Building PaRSEC
    needs nothing from the job."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PMIX_", "PMI_"))}


def bundled_commit():
    """(abbreviated hash, commit date) of the bundled PaRSEC, or None."""
    try:
        top = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True)
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == SOURCE.resolve():
            out = subprocess.run(["git", "-C", str(SOURCE), "log", "-1", "--format=%h %cI"],
                                 capture_output=True, text=True, check=True).stdout.split()
            return out[0], out[1]
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    if COMMIT_FILE.is_file():
        fields = COMMIT_FILE.read_text().split()
        if len(fields) == 2:
            return fields[0], fields[1]
    return None


_MPI_PROBE = """cmake_minimum_required(VERSION 3.21)
project(py_parsec_mpi_probe C)
find_package(MPI COMPONENTS C)
message(STATUS "py-parsec-probe MPI_C_FOUND=${MPI_C_FOUND}")
"""


def _mpi_found(cmake, work, user_args):
    """Whether CMake finds MPI the way PaRSEC looks for it: PaRSEC stops when
    asked for MPI it cannot find, so 'auto' has to look first."""
    probe = work / "mpi-probe"
    shutil.rmtree(probe, ignore_errors=True)
    probe.mkdir(parents=True)
    (probe / "CMakeLists.txt").write_text(_MPI_PROBE)
    result = subprocess.run([cmake, "-S", str(probe), "-B", str(probe / "build"), *user_args],
                            capture_output=True, text=True)
    m = re.search(r"py-parsec-probe MPI_C_FOUND=(\S*)", result.stdout)
    return bool(m) and m.group(1).upper() in ("TRUE", "ON", "1", "YES")


def _cuda_driver():
    """Whether the NVIDIA driver library loads here: PaRSEC links libparsec with
    it, so a CUDA build could not even be imported on a machine without it."""
    import ctypes
    try:
        ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return False


def _level_zero_root():
    """The prefix of the Level Zero that pkg-config reports, or None. PaRSEC's
    Findlevel-zero misses a loader found through pkg-config (it searches a
    directory named after the library file), but finds it from its prefix."""
    try:
        out = subprocess.run(["pkg-config", "--variable=libdir", "level-zero"],
                             capture_output=True, text=True)
    except OSError:
        return None
    libdir = out.stdout.strip()
    if out.returncode or not libdir:
        return None
    libdir = Path(libdir).resolve()
    return str(libdir.parent) if (libdir / "libze_loader.so").exists() else None


def _configured_features(build_dir):
    """The features the configured PaRSEC build has, from its parsec_options.h."""
    headers = sorted(build_dir.rglob("parsec_options.h"))
    text = headers[0].read_text() if headers else ""
    return {f: re.search(rf"^\s*#\s*define\s+{macro}\b", text, re.M) is not None
            for f, (_, _, macro) in FEATURES.items()}


def _parallel():
    if os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL"):
        return ["--parallel"]
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return ["--parallel", str(n)]


def _pc_cflags(pc_file):
    """The Cflags of a pkg-config file, read directly: the bundled build must not
    depend on pkg-config, nor on the pkg-config files of PaRSEC's dependencies."""
    variables, cflags = {}, ""

    def expand(value):
        for _ in range(10):
            new = re.sub(r"\$\{(\w+)\}", lambda m: variables.get(m.group(1), ""), value)
            if new == value:
                break
            value = new
        return value

    for line in pc_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(\w+)\s*=\s*(.*)$", line)
        if m:
            variables[m.group(1)] = expand(m.group(2))
            continue
        m = re.match(r"^Cflags\s*:\s*(.*)$", line, re.I)
        if m:
            cflags = expand(m.group(1))
    flags = shlex.split(cflags)
    return [f[2:] for f in flags if f.startswith("-I")], [f for f in flags if not f.startswith("-I")]


def build_bundled(work):
    """Configure, build and install the bundled PaRSEC under ``work``."""
    if not (SOURCE / "CMakeLists.txt").is_file():
        raise SystemExit("py-parsec: no installed PaRSEC was found, and the bundled PaRSEC "
                         f"source ({SOURCE.relative_to(ROOT)}) is missing: run "
                         "'git submodule update --init', or set PARSEC_ROOT to an installed PaRSEC.")
    cmake = find_cmake()
    if not cmake:
        raise SystemExit("py-parsec: building the bundled PaRSEC needs CMake "
                         f"{'.'.join(map(str, CMAKE_MIN))} or later on the PATH (pip installs it "
                         "in the build environment, except with --no-build-isolation: "
                         "pip install cmake).")
    work = Path(work).resolve()
    build_dir, prefix = work / "build", work / "install"

    want = {f: setting(env) for f, (env, _, _) in FEATURES.items()}
    if want["hip"] == "on" and want["cuda"] == "on":
        raise SystemExit("py-parsec: PaRSEC cannot build CUDA and HIP support together; "
                         "set one of PY_PARSEC_CUDA and PY_PARSEC_HIP to off.")
    if want["hip"] == "on" and want["cuda"] == "auto":
        want["cuda"] = "off"     # otherwise PaRSEC takes CUDA and drops HIP

    user = shlex.split(os.environ.get("PARSEC_CMAKE_ARGS", ""))
    user_options = {}
    for a in user:
        m = re.match(r"-D(\w+)(?::\w+)?=(.*)$", a)
        if m:
            user_options[m.group(1)] = m.group(2)
    problem = _parser_tools_problem(user_options)
    if problem:
        raise SystemExit(
            "py-parsec: building the bundled PaRSEC needs bison 3 or later and flex 2.6 or later, "
            f"to generate the parser of its PTG compiler ({problem[0]}: {problem[1]}). Without "
            "them PaRSEC uses pre-generated files that are out of date at the bundled commit, and "
            "builds wrong PTG code. Install them (macOS: 'brew install bison', then put "
            "\"$(brew --prefix bison)/bin\" first on the PATH; Debian or Ubuntu: 'apt install bison "
            "flex'; conda: 'conda install bison flex'), or name them with "
            "PARSEC_CMAKE_ARGS='-DBISON_EXECUTABLE=... -DFLEX_EXECUTABLE=...'.")
    args = [f"-DCMAKE_INSTALL_PREFIX={prefix}", "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DBUILD_TESTING=OFF",
            "-DPARSEC_WITH_DEVEL_HEADERS=ON", "-DSUPPORT_FORTRAN=OFF"]
    enabled = {}
    for f, (env, option, _) in FEATURES.items():
        if option in user_options:
            want[f] = "auto"     # PARSEC_CMAKE_ARGS decides
            enabled[f] = user_options[option].strip().upper() in ("1", "ON", "YES", "TRUE", "Y")
            continue
        enable = want[f] != "off"
        if f == "mpi" and want[f] == "auto":
            enable = _mpi_found(cmake, work, user)
        if f == "cuda" and want[f] == "auto" and sys.platform != "darwin" and not _cuda_driver():
            log("no NVIDIA driver (libcuda.so.1) here: building without CUDA "
                "(PY_PARSEC_CUDA=on builds it anyway)")
            enable = False
        if f == "level_zero" and enable and "LEVEL_ZERO_ROOT_DIR" not in user_options:
            root = _level_zero_root()
            if root:
                args.append(f"-DLEVEL_ZERO_ROOT_DIR={root}")
        enabled[f] = enable
        args.append(f"-D{option}={'ON' if enable else 'OFF'}")
    commit = bundled_commit()
    if commit and not (SOURCE / ".git").exists():
        # PaRSEC reads its version from git, which the sdist does not have.
        args += [f"-DGIT_COMMIT_HASH={commit[0]}", f"-DGIT_COMMIT_DATE={commit[1]}",
                 "-DGIT_COMMIT_DIRTY=no"]
    # PaRSEC caches what it found (PARSEC_HAVE_CUDA, ...), which a later
    # configuration that turns a feature off would not reset: start over when
    # the configuration changes. An unchanged one rebuilds incrementally.
    signature = work / "configure-args.txt"
    configuration = "\n".join([str(SOURCE), *args, *user]) + "\n"
    if not signature.is_file() or signature.read_text() != configuration:
        shutil.rmtree(build_dir, ignore_errors=True)
    generator = []
    if not (build_dir / "CMakeCache.txt").is_file() and shutil.which("ninja"):
        generator = ["-G", "Ninja"]

    log(f"building the bundled PaRSEC {commit[0] if commit else '(unknown commit)'} in {work}")
    if not (build_dir / "CMakeCache.txt").is_file():
        signature.unlink(missing_ok=True)   # written once the configuration succeeds
        _run([cmake, "-S", SOURCE, "-B", build_dir, *generator, *args, *user],
             env=_without_job_env())
        signature.write_text(configuration)
    # else the build below reconfigures by itself if PaRSEC's CMake files changed
    have = _configured_features(build_dir)
    missing = [NAMES[f] for f in FEATURES if want[f] == "on" and not have[f]]
    if missing:
        raise SystemExit(f"py-parsec: {', '.join(missing)} support was required "
                         f"({', '.join(FEATURES[f][0] + '=on' for f in FEATURES if NAMES[f] in missing)}) "
                         "but PaRSEC's configuration did not find it; see its output above.")
    _run([cmake, "--build", build_dir, *_parallel()], env=_without_job_env())
    shutil.rmtree(prefix, ignore_errors=True)
    _run([cmake, "--install", build_dir])

    pcs = sorted(prefix.glob("lib*/pkgconfig/parsec.pc"))
    if not pcs:
        raise SystemExit(f"py-parsec: the bundled PaRSEC build installed no parsec.pc in {prefix}")
    include_dirs, cflags = _pc_cflags(pcs[0])
    libdir = pcs[0].parent.parent
    log("bundled PaRSEC features: " + ", ".join(
        f"{NAMES[f]} {'yes' if have[f] else 'no'}" for f in FEATURES))
    return PaRSEC(include_dirs, [str(libdir)], cflags, "bundled", bundled=True,
                  prefix=prefix, libdir=libdir, features=have)


_FIX_RPATH = """file(READ_ELF "${FILE}" RPATH rpath RUNPATH runpath)
set(old "${rpath}${runpath}")
string(REPLACE ":" ";" entries "${old}")
set(kept "")
foreach(entry IN LISTS entries)
  if(entry STREQUAL DROP)
    set(entry "$ORIGIN")
  endif()
  list(APPEND kept "${entry}")
endforeach()
list(REMOVE_DUPLICATES kept)
list(JOIN kept ":" new)
if(NOT new STREQUAL old)
  file(RPATH_SET FILE "${FILE}" NEW_RPATH "${new}")
endif()
"""


def _fix_rpath(library, directory, work):
    """Replace the build's library directory in the run path of a copied
    library by the library's own directory: the build directory is temporary
    (and someone else could create it), the libraries are copied side by side."""
    if sys.platform == "darwin":
        subprocess.run(["install_name_tool", "-rpath", str(directory), "@loader_path",
                        str(library)], capture_output=True)
        return
    script = Path(work) / "fix_rpath.cmake"
    script.write_text(_FIX_RPATH)
    subprocess.run([find_cmake(), f"-DFILE={library}", f"-DDROP={directory}", "-P", str(script)],
                   check=True)


def install_into(parsec, package_dir, work):
    """Ship the bundled PaRSEC inside the package, in ``<package>/_parsec``: its
    shared libraries (each under its soname), data files and license. Removes
    a ``_parsec`` left by an earlier bundled build when building against an
    installed PaRSEC."""
    target = Path(package_dir) / "_parsec"
    shutil.rmtree(target, ignore_errors=True)
    if not parsec.bundled:
        return
    lib = target / "lib"
    lib.mkdir(parents=True)
    suffix = "dylib" if sys.platform == "darwin" else "so"
    # lib<name>.so (lib<name>.dylib) is the link-time name, a link to the name
    # the loader looks for; on macOS the versioned names match the glob too.
    links = [f for f in parsec.libdir.glob(f"lib*.{suffix}")
             if re.fullmatch(rf"lib[^.]+\.{suffix}", f.name)]
    for link in sorted(links):
        soname = os.readlink(link) if link.is_symlink() else link.name
        copy = lib / Path(soname).name
        shutil.copyfile(link.resolve(), copy)
        copy.chmod(0o755)
        _fix_rpath(copy, parsec.libdir, work)
    data = parsec.prefix / "share" / "parsec"
    if data.is_dir():
        shutil.copytree(data, target / "share" / "parsec")
    shutil.copyfile(SOURCE / "LICENSE.txt", target / "LICENSE.txt")


def rpath_args():
    """Linker arguments for the extension modules to find the bundled libparsec."""
    origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
    return [f"-Wl,-rpath,{origin}/_parsec/lib"]
