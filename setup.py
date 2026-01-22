"""Setup script for network traffic detection package."""

from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="network-traffic-detection",
    version="1.0.0",
    description="ML-based network traffic classification for VPN, Proxy, and Torrent detection",
    author="Network Guardian Team",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "ntd-generate=src.dataset_generator:main",
            "ntd-train=src.train:main",
            "ntd-detect=src.detector:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: System Administrators",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: System :: Networking :: Monitoring",
    ],
)
