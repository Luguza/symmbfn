# torch 1.9's tensorboard needs distutils.version; setuptools>=60 no longer loads it.
import setuptools._distutils.version  # noqa: F401
