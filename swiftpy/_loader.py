"""Explicit local builds; importing SwiftPy never compiles or downloads code."""
import ctypes, functools, pathlib
ROOT=pathlib.Path(__file__).resolve().parent / '_lib'
@functools.lru_cache(None)
def _open(stem):
    path=ROOT / (stem+'.so')
    if not path.is_file():
        raise RuntimeError('SwiftPy native library missing. Run python build.py in the source directory.')
    return ctypes.CDLL(str(path))
@functools.lru_cache(None)
def core():
    lib=_open('libswiftpy')
    if lib.sp_abi()!=1: raise RuntimeError('Incompatible native SwiftPy ABI')
    return lib
@functools.lru_cache(None)
def infer(d,h):
    m=_open(f'infer_{d}_{h}')
    V=ctypes.c_void_p; N=ctypes.c_size_t; I=ctypes.c_int
    m.sp_state_size.argtypes=[];m.sp_state_size.restype=N
    m.sp_stream.argtypes=[V,V,V,N,V,I];m.sp_stream.restype=I
    m.sp_generate.argtypes=[V,V,N,V,N,I,ctypes.POINTER(N)];m.sp_generate.restype=I
    return m
