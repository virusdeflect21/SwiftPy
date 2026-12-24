"""Optional offline wheel/install route. Primary no-dependency route: python build.py."""
from setuptools import setup, Distribution
from setuptools.command.build_py import build_py
import sys,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
class Binary(Distribution):
 def has_ext_modules(self):return True
class Build(build_py):
 def run(self):
  super().run()
  dst=Path(self.build_lib).resolve()/'swiftpy'/'_lib'
  subprocess.run([sys.executable,str(here/'build.py'),'--portable','--outdir',str(dst)],check=True)
setup(name='swiftpy-byte-lm',version='0.1.0',packages=['swiftpy'],python_requires='>=3.10',description='A NumPy-free CPU training and inference framework for Swift byte models',distclass=Binary,cmdclass={'build_py':Build},install_requires=[])
