"""Runtime bootstrap.

nvdiffrast is not installed into the shared conda env (it is used by running trainings).  It was compiled for this
environment and placed in a private directory that only this package puts on sys.path.
"""
import os
import sys

PRIVATE = os.environ.get("MVDS_PRIVATE_LIB", "/root/zc_pylib")
if os.path.isdir(PRIVATE) and PRIVATE not in sys.path:
    sys.path.insert(0, PRIVATE)


def raster():
    import nvdiffrast.torch as dr

    return dr
