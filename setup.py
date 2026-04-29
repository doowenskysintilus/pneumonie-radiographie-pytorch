from setuptools import setup, find_packages

setup(
    name='ml-project',
    version='0.1',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'torch',
        'torchvision',
        'matplotlib',
        'numpy',
        'pandas',
        'fastapi',
        'uvicorn',
    ],
)
from setuptools import setup, find_packages

setup(
    name='ml-project',
    version='0.1',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'torch',
        'torchvision',
        'matplotlib',
        'numpy',
        'pandas',
        'fastapi',
        'uvicorn',
    ],
)
