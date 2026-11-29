template<typename T>
struct ArrayView {
  T* __restrict__ ptr;
  int size;
};

__global__ void sigmoid_kernel(ArrayView<const float> input, ArrayView<const float> output) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output.size) {
    output[idx] = fmaxf(0, input[idx]);
  }
}

