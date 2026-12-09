import numpy as np

class ReLU:
  output: np.ndarray
  
  def forward(self, inputs):
    self.output = np.maximum(0, inputs)