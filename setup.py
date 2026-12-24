from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension

setup(
    name="vol-lab",
    version="1.0",
    packages=find_packages(),
    ext_modules=[
        Pybind11Extension(
            "src.engines.native",
            ["cpp/kernels.cpp"],
            cxx_std=17,
            extra_compile_args=["-O3"],
        )
    ],
)
