"""
Setup script for Multi-Agent Memory Interference Research
"""

from setuptools import setup, find_packages

setup(
    name="memagents",
    version="0.1.0",
    description="Multi-Agent Memory Interference Research for ICLR 2026",
    author="Aarushi Singh",
    author_email="emailaarushihere@gmail.com",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "google-generativeai>=0.3.0",
        "openai>=1.0.0",
        "chromadb>=0.4.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "python-dotenv>=1.0.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "black>=23.3.0",
            "flake8>=6.0.0",
        ],
        "viz": [
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
        ]
    }
)
