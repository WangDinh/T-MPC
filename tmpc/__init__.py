import ctypes
import os
import sys

# The pip-installed torch wheel resolves libstdc++ from the system (/lib64), which is too old for the
# conda-forge scipy that pyfmi imports ("GLIBCXX_3.4.30 not found" when torch is imported first).
# Loading the conda env's newer libstdc++ up front makes every later import reuse it.
_env_libstdcxx = os.path.join(sys.prefix, "lib", "libstdc++.so.6")
if sys.platform.startswith("linux") and os.path.exists(_env_libstdcxx):
    ctypes.CDLL(_env_libstdcxx, mode=ctypes.RTLD_GLOBAL)
