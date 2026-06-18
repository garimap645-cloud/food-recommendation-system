from setuptools import setup, find_packages

setup(
    name="food-recommendation-system",
    version="1.0.0",
    author="Your Name",
    description="Content-based food recommendation engine using cosine similarity",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
    ],
    entry_points={
        "console_scripts": [
            "food-rec=main:main",
        ]
    },
)
