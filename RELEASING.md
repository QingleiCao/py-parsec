# Releasing py-parsec

py-parsec is published on PyPI as `python-parsec` (PyPI refuses `py-parsec`
as too similar to the unrelated `pyparsec`), as a source distribution only:
the extension modules have to be compiled against the user's PaRSEC, or
against the bundled PaRSEC built with the MPI and GPU libraries of the user's
machine, so there are no wheels. The sdist contains the bundled PaRSEC
(`third_party/parsec`, a git submodule) and records its commit in
`third_party/parsec-commit.txt`; making an sdist without the submodule fails.

## One-time setup

1. On PyPI, add a trusted publisher for the `python-parsec` project (pending
   publisher for a first release): owner `QingleiCao`, repository
   `py-parsec`, workflow `release.yml`, environment `pypi`.
2. In the GitHub repository settings, create an environment named `pypi`
   (optionally with required reviewers).

## Each release

1. Make sure CI passes on `main`.
2. Set the version in `pyproject.toml` and move the `Unreleased` entries of
   `CHANGELOG.md` under the new version with its date.
3. Commit, then tag and push: `git tag v0.1.0 && git push origin v0.1.0`.
4. The `release` workflow builds the sdist, checks it, builds and tests it
   against PaRSEC `master` and with the bundled PaRSEC, publishes it to PyPI
   and attaches it to a GitHub release.
5. Add the version to the Spack recipe
   (`packaging/spack/spack_repo/py_parsec/packages/py_python_parsec/package.py`)
   with the sdist's sha256, which `spack checksum py-python-parsec <version>`
   prints, and commit it.

## Updating the bundled PaRSEC

1. Pick a PaRSEC `master` commit that the CI jobs building `master` pass with.
2. Move the submodule to it and commit:
   `git -C third_party/parsec fetch origin && git -C third_party/parsec checkout <commit> && git add third_party/parsec`.
3. Note the new commit in `CHANGELOG.md`; CI installs the sdist with it.
