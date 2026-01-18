# setup.py (at project root)

from setuptools import setup, find_packages
import io
import os

# Grab the long description from README.md
this_directory = os.path.abspath(os.path.dirname(__file__))
with io.open(os.path.join(this_directory, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="dric_divine_closure",
    version="0.1.0",
    author="Derek Devine <dmdevine@uvm.edu>",
    author_email="dmdevine@uvm.edu",
    description="DRIC Divine Closure: Automated selection of moment-closure methods for birth–death processes",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/DDevine-source/dric_divine_closure",
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
    ],
    packages=find_packages(exclude=["tests", "examples"]),
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.19.0",
        "scipy>=1.5.0",
        "matplotlib>=3.2.0",
        "numba>=0.53.0",
    ],

    # ------------------------------------------------------------
    # Bundle precomputed heatmap images under data/
    # ------------------------------------------------------------
    include_package_data=True,
    package_data={
        # any .png in dric_divine_closure/data will be included
        "dric_divine_closure": ["data/*.png"],
    },

    entry_points={
        "console_scripts": [
            # After `pip install -e .`, `dric_gui` will launch your GUI
            "dric_gui = dric_divine_closure.gui:main",
        ],
    },
)



