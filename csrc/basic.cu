#include <cassert>
#include <chrono>
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <random>

// You may increase this value to test larger matrices
// But it will be slow on CPU
constexpr int MAXN = 1 << 28;

void vectorAddCPU(float *a, float *b, float *c, const int N) {
  for (int i = 0; i < N; ++i) {
    c[i] = a[i] + b[i];
  }
}

void initialize(float *a, float *b, const int N) {
  auto gen = std::mt19937(2024);
  auto dis = std::uniform_real_distribution<float>(-1.0, 1.0);
  for (int i = 0; i < N; ++i) {
    a[i] = dis(gen);
  }
  for (int i = 0; i < N; ++i) {
    b[i] = dis(gen);
  }
}

bool compare(float *a, float *b, const int N) {
  for (int i = 0; i < N; ++i) {
    if (std::abs(a[i] - b[i]) > 1e-3) {
      printf("Mismatch at index %d: %f vs %f\n", i, a[i], b[i]);
      return false;
    }
  }
  printf("Results match\n");
  return true;
}

__global__ void vectorAddGPU(float *a, float *b, float *c, const int N) {
  // Implement your vector add kernel here
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < N){
    c[i] = a[i] + b[i];
  }
}

int main() {
  float *a, *b, *c;
  a = new float[MAXN];
  b = new float[MAXN];
  c = new float[MAXN];
  initialize(a, b, MAXN);

  // CPU computation
  auto start = std::chrono::high_resolution_clock::now();
  vectorAddCPU(a, b, c, MAXN);
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed = end - start;
  printf("CPU time: %.3fs\n", elapsed.count());

  // ************** START GPU MEMORY ALLOCATION **************
  // Implement your code here
  float *d_a = nullptr;
  float *d_b = nullptr;
  float *d_c = nullptr;

  size_t bytes = static_cast<size_t>(MAXN) * sizeof(float);

  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);

  cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);

  int threads = 256;

  int blocks = (MAXN + threads - 1) / threads;

  
  // ************** START GPU COMPUTATION **************
  start = std::chrono::high_resolution_clock::now();
  // Implement your code here
  vectorAddGPU<<<blocks, threads>>>(d_a, d_b, d_c, MAXN);

  cudaError_t launchError = cudaGetLastError();

  if (launchError != cudaSuccess) {
    printf("Kernel launch failed: %s\n",
           cudaGetErrorString(launchError));
  }

  cudaError_t executionError = cudaDeviceSynchronize();

  if (executionError != cudaSuccess) {
    printf("Kernel execution failed: %s\n",
           cudaGetErrorString(executionError));
  }
  
  float *result = new float[MAXN];

  cudaError_t copyError = cudaMemcpy(
    result,
    d_c,
    bytes,
    cudaMemcpyDeviceToHost
  );

  if (copyError != cudaSuccess) {
    printf("Copy result failed: %s\n",
           cudaGetErrorString(copyError));
    return 1;
  }

  end = std::chrono::high_resolution_clock::now();

  // Copy the result from GPU to CPU
  if (compare(c, result, MAXN)) {
    std::chrono::duration<double> new_elapsed = end - start;
    printf("GPU time: %.3fs\n", new_elapsed.count());
    printf("Speedup: %.2fx\n", elapsed.count() / new_elapsed.count());
  }
}