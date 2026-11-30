import cupy as cp

class LayerDense:
  weights: cp.ndarray
  biases: cp.ndarray
  output: cp.ndarray
  def __init__(self, n_inputs, n_neurons):
    self.weights = 0.01 * cp.random.randn(n_inputs, n_neurons)
    self.biases = cp.zeros((1, n_neurons))
  
  def forward(self, inputs):
    self.output = inputs @ self.weights + self.biases