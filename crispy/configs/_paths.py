"""Resolve instrument inputs and outputs for checkout and installed use."""

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def configure_paths(par, code_root, output_dir, wavecal_dir, default_wavecal=None):
    par._uses_package_data = code_root is None
    par.codeRoot = os.fspath(PACKAGE_ROOT if code_root is None else code_root)
    par.prefix = os.path.join(par.codeRoot, "ReferenceFiles")

    output_root = Path.cwd() if code_root is None else par.codeRoot
    if output_dir is None:
        par.exportDir = os.path.join(output_root, "SimResults")
        par.unitTestsOutputs = os.path.join(output_root, "unitTestsOutputs")
    else:
        par.exportDir = os.fspath(output_dir)
        par.unitTestsOutputs = os.path.join(output_dir, "unitTestsOutputs")

    if wavecal_dir is None and default_wavecal is not None:
        wavecal_dir = os.path.join(par.prefix, default_wavecal)
    if wavecal_dir is not None:
        # Legacy callers append filenames directly and expect a trailing slash.
        par.wavecalDir = os.fspath(wavecal_dir).rstrip("/\\") + "/"


def calibration_write_dir(par, directory=None):
    """Require a working directory for changes to calibration files."""
    if directory is None:
        directory = getattr(par, "wavecalDir", None)
    if directory is None:
        raise ValueError("Set wavecal_dir to a writable calibration directory.")

    if getattr(par, "_uses_package_data", False):
        target = Path(directory).resolve()
        if target == PACKAGE_ROOT or PACKAGE_ROOT in target.parents:
            raise ValueError(
                "Set wavecal_dir or par.outdir to a writable calibration directory "
                "outside the CRISPY package."
            )
    return os.fspath(directory)
