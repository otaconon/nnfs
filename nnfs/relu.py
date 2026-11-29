import cupy as cp

class ReLU:
  def forward(self, inputs):
    self.output = cp.maximum(0, inputs)