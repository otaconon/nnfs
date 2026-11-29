template<typename T>
struct MatrixView {
  T* __restrict__ ptr;
  int rows;
  int cols;
  int ld;
};

template<typename T>
__global__ void add_kernel(MatrixView<const T> A, MatrixView<const T> B, MatrixView<T> C) {
  size_t col = blockIdx.x * blockDim.x + threadIdx.x;
  size_t row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < C.rows && col < C.cols) {
    C.ptr[row*C.ld + col] = A.ptr[row*A.ld + col] + B.ptr[row*B.ld + col];
  }
}

template<typename T>
__global__ void mult_kernel(MatrixView<const T> A, MatrixView<const T> B, MatrixView<T> C) {
  size_t col = blockIdx.x * blockDim.x + threadIdx.x;
  size_t row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < C.rows && col < C.cols) {
    T dot = 0;
    for (size_t k = 0; k < A.cols; k++) {
      dot += A.ptr[row*A.ld + k] * B.ptr[k*B.ld + col];
    }
    C.ptr[row*C.ld + col] = dot;
  }
}