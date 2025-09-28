"""
Setup script for Reviews Analysis Pipeline
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="reviews-analysis",
    version="1.0.0",
    author="Franz Castillo",
    author_email="",
    description="A comprehensive toolkit for scraping Google Maps reviews and building AI models for review analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/FranzCastillo/Reviews-Analysis",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    install_requires=requirements,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "Topic :: Internet :: WWW/HTTP :: Indexing/Search",
    ],
    python_requires=">=3.8",
    entry_points={
        "console_scripts": [
            "reviews-analysis=main:main",
        ],
    },
    package_data={
        "": ["config/*.yaml", "examples/*.py"],
    },
)