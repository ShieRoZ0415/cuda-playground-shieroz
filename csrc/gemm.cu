#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <random>

// You may increase this value to test larger matrices
// But it will be slow on CPU
constexpr int MAXN = 256;

/**
 * @brief A naive implementation of matrix multiplication on CPU.
 * Perform C = A * B, where A is M x K, B is K x N, and C is M x N.
 */
void naiveSgemm(float *a, float *b, float *c, const int M, const int N,
                const int K) {
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float sum = 0.0;
      for (int k = 0; k < K; ++k) {
        sum += a[m * K + k] * b[k * N + n];
      }
      c[m * N + n] = sum;
    }
  }
}

/**
 * @brief A naive implementation of matrix multiplication on GPU.
 * Perform C = A * B, where A is M x K, B is K x N, and C is M x N.
 */
__global__ void naiveSgemm2D(float *a, float *b, float *c, const int M, const int N, const int K) {
  int m = blockIdx.x * blockDim.x + threadIdx.x; // Row index
  int n = blockIdx.y * blockDim.y + threadIdx.y; // Column index
  if (m < M && n < N) {
    float sum = 0.0;
    for (int k = 0; k < K; ++k) {
      sum += a[m * K + k] * b[k * N + n];
    }
    c[m * N + n] = sum;
  }
}

constexpr int TILE = 16;

__global__ void tiledSgemm(
  const float *__restrict__ a,
  const float *__restrict__ b,
  float *__restrict__ c,
  const int M, 
  const int N,
  const int K){
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0.0f;

    int tileCount = (K + TILE - 1) / TILE;

    for(int i = 0; i < tileCount; i++){
      int aCol = i * TILE + tx;
      int bRow = i * TILE + ty;

      if (row < M && aCol < K) {
        tileA[ty][tx] = a[row * K + aCol];
      } else {
        tileA[ty][tx] = 0.0f;
      }
      if (bRow < K && col < N) {
        tileB[ty][tx] = b[bRow * N + col];
      } else {
        tileB[ty][tx] = 0.0f;
      }

      __syncthreads();

      for(int k = 0; k < TILE; k++){
        sum += tileA[ty][k] * tileB[k][tx];
      }

      __syncthreads();
    }

    if(row < M && col < N){
      c[row * N + col] = sum;
    }
  }

void launchTiledSgemm(
  const float *__restrict__ a,
  const float *__restrict__ b,
  float *__restrict__ c,
  const int M, 
  const int N,
  const int K){
    dim3 block(TILE, TILE);
    dim3 grid(
      (N + TILE - 1) / TILE,
      (M + TILE - 1) / TILE
    );

    tiledSgemm<<<grid, block>>>(a, b, c, M, N, K);
}

/**
 * @brief Launch naiveSgemm2D kernel.
 */
void launchSgemm2D(float *a, float *b, float *c, const int M, const int N,
                   const int K) {
  dim3 block(16, 16); // 256 threads per block (16 * 16 = 256)
  dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
  naiveSgemm2D<<<grid, block>>>(a, b, c, M, N, K);
}

void initialize(float *a, float *b, float *c, const int M, const int N,
                const int K) {
  auto gen = std::mt19937(2024);
  auto dis = std::uniform_real_distribution<float>(-1.0, 1.0);
  for (int i = 0; i < M * K; ++i) {
    a[i] = dis(gen);
  }
  for (int i = 0; i < K * N; ++i) {
    b[i] = dis(gen);
  }
  for (int i = 0; i < M * N; ++i) {
    c[i] = 0.0;
  }
}

bool compare(
  const float *reference,
  const float *result,
  const int size,
  const char *name
){
  for(int i = 0; i < size; i++){
    if(std::abs(reference[i] - result[i]) > 1e-2f){
      printf(
        "%s mismatch at index %d : %f vs %f\n",
        name, i, reference[i], result[i]
      );
      return false;
    }
  }

  printf("%s results match\n", name);
  return true;
}

/** 
 * @brief Launch sgemm using cuBLAS
 */
void launchCublasSgemm(float *a, float *b, float *c, const int M, const int N,
                       const int K) {
  cublasHandle_t handle;
  cublasCreate(&handle);
  float alpha = 1.0;
  float beta = 0.0;
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, b, N, a, K,
              &beta, c, N);
}


int main() {
  float *a, *b, *c;
  a = new float[MAXN * MAXN];
  b = new float[MAXN * MAXN];
  c = new float[MAXN * MAXN];
  float *c_naive = new float[MAXN * MAXN];
  float *c_tiled = new float[MAXN * MAXN];
  float *c_cublas = new float[MAXN * MAXN];
  initialize(a, b, c, MAXN, MAXN, MAXN);

  // ********** CPU **********
  auto start = std::chrono::high_resolution_clock::now();
  naiveSgemm(a, b, c, MAXN, MAXN, MAXN);
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed = end - start;
  printf("CPU time: %.3fs\n", elapsed.count());
  

  

  float *d_a, *d_b, *d_c;
  cudaMalloc(&d_a, MAXN * MAXN * sizeof(float));
  cudaMalloc(&d_b, MAXN * MAXN * sizeof(float));
  cudaMalloc(&d_c, MAXN * MAXN * sizeof(float));
  cudaMemcpy(d_a, a, MAXN * MAXN * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, MAXN * MAXN * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_c, c, MAXN * MAXN * sizeof(float), cudaMemcpyHostToDevice);

  // ********** GPU **********
  start = std::chrono::high_resolution_clock::now();
  launchSgemm2D(d_a, d_b, d_c, MAXN, MAXN, MAXN);
  cudaDeviceSynchronize();
  end = std::chrono::high_resolution_clock::now();
  elapsed = end - start;
  printf("GPU time: %.3fs\n", elapsed.count());
  cudaMemcpy(c_naive, d_c, MAXN * MAXN *sizeof(float), cudaMemcpyDeviceToHost);
  compare(c, c_naive, MAXN * MAXN, "Naive GPU");

  // ********** Tiled GPU **********
start = std::chrono::high_resolution_clock::now();
launchTiledSgemm(d_a, d_b, d_c, MAXN, MAXN, MAXN);
cudaDeviceSynchronize();
end = std::chrono::high_resolution_clock::now();
elapsed = end - start;
printf("Tiled GPU time: %.3fs\n", elapsed.count());
cudaMemcpy(
    c_tiled,
    d_c,
    MAXN * MAXN * sizeof(float),
    cudaMemcpyDeviceToHost
);
compare(c, c_tiled, MAXN * MAXN, "Tiled GPU");

  // ********** cuBLAS **********
start = std::chrono::high_resolution_clock::now();
launchCublasSgemm(d_a, d_b, d_c, MAXN, MAXN, MAXN);
cudaDeviceSynchronize();
end = std::chrono::high_resolution_clock::now();
elapsed = end - start;
printf("cuBLAS time: %.3fs\n", elapsed.count());
cudaMemcpy(
    c_cublas,
    d_c,
    MAXN * MAXN * sizeof(float),
    cudaMemcpyDeviceToHost
);
compare(c, c_cublas, MAXN * MAXN, "cuBLAS");
  
cudaFree(d_a);
cudaFree(d_b);
cudaFree(d_c);

delete[] a;
delete[] b;
delete[] c;

delete[] c_naive;
delete[] c_tiled;
delete[] c_cublas;
}
