# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
"""The setuptools build backend, plus CMake (and Ninja when there is no make)
in the build environment when the bundled PaRSEC is built and they are not
installed. See parsec_bundle."""

from setuptools import build_meta as _setuptools
from setuptools.build_meta import *  # noqa: F401,F403 - the PEP 517 hooks

import parsec_bundle


def _extra():
    try:
        return parsec_bundle.build_requirements()
    except SystemExit:
        return []  # the build itself reports the problem, with its message


def get_requires_for_build_wheel(config_settings=None):
    return _setuptools.get_requires_for_build_wheel(config_settings) + _extra()


def get_requires_for_build_editable(config_settings=None):
    return _setuptools.get_requires_for_build_editable(config_settings) + _extra()
