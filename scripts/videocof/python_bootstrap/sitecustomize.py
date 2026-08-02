import inspect
import os
import sys
from collections import namedtuple

import numpy as np


if not hasattr(inspect, "getargspec"):
    ArgSpec = namedtuple("ArgSpec", ["args", "varargs", "keywords", "defaults"])

    def getargspec(func):
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = getargspec


for name, value in {
    "bool": np.bool_,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "unicode": str,
    "str": str,
}.items():
    if not hasattr(np, name):
        setattr(np, name, value)


extra_site_packages = os.environ.get("VIDEOCOF_EXTRA_SITE_PACKAGES", "")
for raw_path in extra_site_packages.split(os.pathsep):
    path = raw_path.strip()
    if not path:
        continue
    if os.path.isdir(path) and path not in sys.path:
        sys.path.append(path)
