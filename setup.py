import os
import sys

import numpy as np
from setuptools import Extension, setup

np_inc = np.get_include()
npyrandom_lib = os.path.join(os.path.dirname(os.path.dirname(np_inc)), "random", "lib")

extra_compile = []
libs = ["npyrandom"]
if sys.platform == "win32":
    extra_compile += ["/O2"]
else:
    extra_compile += ["-O3", "-std=c99", "-Wall", "-Wno-unused-function"]
    libs.append("m")
if os.environ.get("STREAMSAMPLING_ASAN"):
    extra_compile += ["-fsanitize=address", "-fno-omit-frame-pointer", "-O1", "-g"]

ext = Extension(
    "streamsampling._core",
    sources=[
        "src/streamsampling/_core.c",
        "src/streamsampling/ss_store.c",
        "src/streamsampling/ss_unweighted.c",
        "src/streamsampling/ss_weighted.c",
        "src/streamsampling/ss_util.c",
        "src/streamsampling/ss_seq.c",
    ],
    include_dirs=[np_inc, "src/streamsampling"],
    library_dirs=[npyrandom_lib],
    libraries=libs,
    define_macros=[
        ("NPY_NO_DEPRECATED_API", "NPY_2_0_API_VERSION"),
        ("NPY_TARGET_VERSION", "NPY_2_0_API_VERSION"),
    ],
    extra_compile_args=extra_compile,
    extra_link_args=["-fsanitize=address"] if os.environ.get("STREAMSAMPLING_ASAN") else [],
)

setup(ext_modules=[ext])
