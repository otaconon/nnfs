import cupy as cp
import pytest
from nnfs.cuda_helpers.matrix import to_view

def run_kernel(kernel, a, b):
  c = cp.zeros((a.shape[0], b.shape[1]), dtype=cp.float32)
  rows = a.shape[0]
  cols = a.shape[1]
  block = (16, 16)
  grid = ((rows + 15) // 16, (cols + 15) // 16)
  kernel(grid, block, (to_view(a), to_view(b), to_view(c)))
  return c

def test_to_view_layout():
  a = cp.zeros((4, 6), dtype=cp.float32)
  v = to_view(a)
  assert (v["rows"], v["cols"], v["ld"]) == (4, 6, 6)
  assert v["ptr"] == a.data.ptr

@pytest.mark.parametrize("shape", [(10,1), (1,1), (257,1), (5, 7), (33, 1), (64, 64)])
def test_add_matches_cupy(add_kernel, shape):
  a = cp.random.rand(*shape).astype(cp.float32)
  b = cp.random.rand(*shape).astype(cp.float32)
  c = run_kernel(add_kernel, a, b)
  cp.testing.assert_allclose(c, a + b)
  
@pytest.mark.parametrize("shapes", [((10,1), (1,10)), ((5, 7), (7, 5)), ((64, 64), (64, 64))])
def test_mult_matches_cupy(mult_kernel, shapes):
  a = cp.random.rand(*shapes[0]).astype(cp.float32)
  b = cp.random.rand(*shapes[1]).astype(cp.float32)
  c = run_kernel(mult_kernel, a, b)
  cp.testing.assert_allclose(c, a @ b, rtol=1e-5, atol=1e-6)