import cupy as cp
from nnfs.cuda_helpers import matrix

class LayerDense:
  weights: cp.ndarray
  biases: cp.ndarray
  output: cp.ndarray
  def __init__(self, n_inputs, n_neurons):
    self.weights = 0.01 * cp.random.randn(n_inputs, n_neurons)
    self.biases = cp.zeros((1, n_neurons))
  
  def forward(self, inputs):
    self.output = matrix.matmul(inputs, self.weights) + self.biases