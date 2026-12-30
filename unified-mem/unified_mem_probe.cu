#include <cstdio>
#include <cuda_runtime.h>

__global__ void read_sum(const float* a, float* out, long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  float s = 0.0f;
  for (long j = i; j < n; j += (long)gridDim.x * blockDim.x) s += a[j];
  atomicAdd(out, s);
}
__global__ void fill(float* a, float v, long n) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  for (long j = i; j < n; j += (long)gridDim.x * blockDim.x) a[j] = v;
}

static double now_ms() {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main() {
  int dev = 0; cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  printf("device: %s  sm_%d%d  unifiedMem=%d  pageableMemAccess=%d\n",
         prop.name, prop.major, prop.minor, prop.unifiedAddressing, prop.pageableMemoryAccess);
  long n = 256L * 1024 * 1024; // 256M floats = 1 GiB
  size_t bytes = n * sizeof(float);
  float* m = nullptr;
  cudaError_t e = cudaMallocManaged(&m, bytes);
  printf("cudaMallocManaged 1GiB: %s\n", cudaGetErrorString(e));
  if (e != cudaSuccess) return 1;
  float* out = nullptr; cudaMallocManaged(&out, sizeof(float));

  // CPU writes, GPU reads (coherent unified memory, no explicit copy)
  double t0 = now_ms();
  for (long i = 0; i < n; i++) m[i] = 1.0f;
  double t1 = now_ms();
  *out = 0.0f;
  read_sum<<<1024, 256>>>(m, out, n);
  cudaDeviceSynchronize();
  double t2 = now_ms();
  printf("CPU write 1GiB: %.1f ms (%.1f GB/s)\n", t1 - t0, bytes / (t1 - t0) / 1e6);
  printf("GPU read  1GiB (managed, zero-copy): %.1f ms (%.1f GB/s)  sum=%.0f\n",
         t2 - t1, bytes / (t2 - t1) / 1e6, *out);

  // GPU writes, CPU reads
  t0 = now_ms();
  fill<<<1024, 256>>>(m, 2.0f, n);
  cudaDeviceSynchronize();
  t1 = now_ms();
  double s = 0; for (long i = 0; i < n; i += 1024) s += m[i];
  t2 = now_ms();
  printf("GPU write 1GiB (managed): %.1f ms (%.1f GB/s)\n", t1 - t0, bytes / (t1 - t0) / 1e6);
  printf("CPU read  (strided) after GPU write: %.1f ms  sample_sum=%.0f\n", t2 - t1, s);

  cudaFree(m); cudaFree(out);
  printf("OK\n");
  return 0;
}
