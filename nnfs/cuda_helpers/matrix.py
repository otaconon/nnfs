from pathlib import Path

import cupy as cp
import numpy as np

matrix_view_dtype = np.dtype([
  ("ptr", np.uintp),
  ("rows", np.int32),
  ("cols", np.int32),
  ("ld", np.int32),
], align=True)

KERNELS = Path(__file__).resolve().parents[1] / 'kernels'
math_module = cp.RawModule(
  code=(KERNELS / 'math.cu').read_text(),
  options=(f'-I{KERNELS}', '-lineinfo'),
  name_expressions=['add_kernel<float>', 'mult_kernel<float>'],
)
add_kernel = math_module.get_function('add_kernel<float>')
mult_kernel = math_module.get_function('mult_kernel<float>')

def to_view(arr: cp.ndarray):
  if arr.ndim not in (1, 2): raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D")
  rows, cols = arr.shape[0], arr.shape[1] if arr.ndim == 2 else 1
  ld = arr.strides[0] // arr.itemsize
  return np.array((arr.data.ptr, rows, cols, ld), dtype=matrix_view_dtype)[()]

def matmul(a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
  c = cp.zeros((a.shape[0], b.shape[1]), dtype=cp.float32)
  rows, cols = c.shape[0], c.shape[1]
  block = (16, 16)
  grid = ((cols + 15)//16, (rows + 15)//16)
  mult_kernel(grid, block, (to_view(a), to_view(b), to_view(c)))
  return c

def matadd(a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
  c = cp.zeros((a.shape[0], b.shape[1]), dtype=cp.float32)
  rows, cols = c.shape[0], c.shape[1]
  block = (16, 16)
  grid = ((cols + 15)//16, (rows + 15)//16)
  add_kernel(grid, block, (to_view(a), to_view(b), to_view(c)))
  return c