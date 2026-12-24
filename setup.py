"""Optional offline wheel/install route. Primary no-dependency route: python build.py."""
from setuptools import setup, Distribution
from setuptools.command.build_py import build_py
import sys,subprocess,os
from pathlib import Path
here=Path(__file__).resolve().parent
class Binary(Distribution):
 def has_ext_modules(self):return True
class Build(build_py):
 def run(self):
  super().run()
  dst=Path(self.build_lib).resolve()/'swiftpy'/'_lib'
  subprocess.run([sys.executable,str(here/'build.py'),'--portable','--outdir',str(dst)],check=True)
  if os.environ.get('SWIFTPY_BUILD_CUDA')=='1':
   subprocess.run([sys.executable,str(here/'build_cuda.py'),'--outdir',str(dst)],check=True)
  else:
   # A previous opt-in local build must not leak a CUDA library into a CPU wheel.
   (dst/'libswiftpy_cuda.so').unlink(missing_ok=True)
setup(name='swiftpy-byte-lm',version='0.1.0',packages=['swiftpy'],python_requires='>=3.10',description='A NumPy-free training and inference framework for Swift byte models, with optional CUDA',distclass=Binary,cmdclass={'build_py':Build},install_requires=[],
      extras_require={'hf': ['datasets>=4,<6'], 'parquet': ['pyarrow>=21'],
                      'streaming': ['datasets>=4,<6', 'pyarrow>=21']})
