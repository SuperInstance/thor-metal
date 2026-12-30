// corruption_probe.cu — silent-corruption probe for the Thor unified pool (exp #11)
// Injects CPU-side bit flips into a buffer between a GPU write and a GPU read/checksum,
// and records what notices at every layer the program can call: CUDA error codes,
// kernel-side mismatch counters, CPU-side compare, and (via the runner) dmesg / Xid / ECC.
//
// Modes:
//   managed                      cudaMallocManaged; GPU fill; CPU flip via hostPtr; GPU verify
//   managed_prefetch_host        same, but cudaMemPrefetchAsync(to host) before flip
//   managed_prefetch_roundtrip   prefetch to host, flip, prefetch back to device, verify
//   device                       cudaMalloc control: D2H copy, flip host copy, H2D, verify
//   host_malloc                  plain host malloc buffer used directly as kernel source
//   host_registered              cudaHostAlloc(mapped) buffer used as kernel source
//
// Build: nvcc -O3 -arch=sm_110a -std=c++17 -o corruption_probe corruption_probe.cu
// Usage: ./corruption_probe --mode managed --bytes 67108864 --flip 8:0,33554432:7 --seed 12345 --out out.json

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <string>
#include <sstream>
#include <vector>
#include <fstream>

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

__host__ __device__ __forceinline__ unsigned int pattern(unsigned long long i, unsigned int seed) {
  unsigned long long x = i * 0x9e3779b97f4a7c15ULL + (unsigned long long)seed * 0x100000001b3ULL;
  x ^= x >> 29;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 32;
  return (unsigned int)x;
}

__global__ void fill_pattern_kernel(unsigned int *a, unsigned long long n, unsigned int seed) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  for (; i < n; i += stride) a[i] = pattern(i, seed);
}

__global__ void verify_pattern_kernel(const unsigned int *a, unsigned long long n,
                                      unsigned int seed, unsigned long long *mismatch,
                                      unsigned long long *first_bad, unsigned long long *xor_sum,
                                      unsigned long long *sum) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long lx = 0, ls = 0;
  for (; i < n; i += stride) {
    unsigned int v = a[i];
    if (v != pattern(i, seed)) {
      atomicAdd(mismatch, 1ULL);
      atomicMin(first_bad, i);
    }
    lx ^= (unsigned long long)v;
    ls += (unsigned long long)v;
  }
  if (lx) atomicXor(xor_sum, lx);
  if (ls) atomicAdd(sum, ls);
}

__global__ void record_ptr_kernel(unsigned long long *out, const void *p) {
  *out = (unsigned long long)(uintptr_t)p;
}

static const int kThreads = 256;
static int grid_for(unsigned long long n) {
  unsigned long long blocks = (n + kThreads - 1) / kThreads;
  if (blocks > 1048576ULL) blocks = 1048576ULL;
  if (blocks < 1) blocks = 1;
  return (int)blocks;
}

struct Flip { unsigned long long off; int bit; };

static std::string esc(const std::string &s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o;
}
static std::string errstr(cudaError_t e) {
  if (e == cudaSuccess) return "none";
  return std::string(cudaGetErrorString(e));
}
static std::string ptrstr(const void *p) {
  char buf[32];
  snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)(uintptr_t)p);
  return std::string(buf);
}

struct VerifyResult {
  unsigned long long mismatches = 0, first_bad = ~0ULL, xor_sum = 0, sum = 0;
  double ms = 0;
  cudaError_t err_sync = cudaSuccess;
};

static VerifyResult gpu_verify(const unsigned int *d_ptr, unsigned long long n, unsigned int seed) {
  VerifyResult r;
  unsigned long long *d_mis = nullptr, *d_first = nullptr, *d_xor = nullptr, *d_sum = nullptr;
  cudaMalloc(&d_mis, 8); cudaMalloc(&d_first, 8); cudaMalloc(&d_xor, 8); cudaMalloc(&d_sum, 8);
  unsigned long long init_first = ~0ULL;
  cudaMemcpy(d_mis, &r.mismatches, 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_first, &init_first, 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_xor, &r.xor_sum, 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_sum, &r.sum, 8, cudaMemcpyHostToDevice);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  verify_pattern_kernel<<<grid_for(n), kThreads>>>(d_ptr, n, seed, d_mis, d_first, d_xor, d_sum);
  cudaEventRecord(e1);
  r.err_sync = cudaEventSynchronize(e1);
  if (r.err_sync != cudaSuccess) r.err_sync = cudaDeviceSynchronize();
  float ms = 0;
  cudaEventElapsedTime(&ms, e0, e1);
  r.ms = ms;
  cudaMemcpy(&r.mismatches, d_mis, 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(&r.first_bad, d_first, 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(&r.xor_sum, d_xor, 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(&r.sum, d_sum, 8, cudaMemcpyDeviceToHost);
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaFree(d_mis); cudaFree(d_first); cudaFree(d_xor); cudaFree(d_sum);
  return r;
}

struct CpuVerify {
  unsigned long long mismatches = 0, first_bad = ~0ULL;
  long long memcmp_bytes_diff = -1; // -1 = not run
  double ms = 0;
};

// CPU-side compare: direct per-word pattern compare (always), plus memcmp against a
// materialized expected buffer when bytes <= 512 MiB.
static CpuVerify cpu_verify(const unsigned int *a, unsigned long long n, unsigned int seed,
                            const std::vector<unsigned int> *expected) {
  CpuVerify r;
  double t0 = now_ms();
  for (unsigned long long i = 0; i < n; i++) {
    if (a[i] != pattern(i, seed)) {
      r.mismatches++;
      if (r.first_bad == ~0ULL) r.first_bad = i;
    }
  }
  if (expected && expected->size() == n) {
    int m = memcmp(a, expected->data(), n * sizeof(unsigned int));
    if (m == 0) {
      r.memcmp_bytes_diff = 0;
    } else {
      const unsigned char *pa = (const unsigned char *)a;
      const unsigned char *pb = (const unsigned char *)expected->data();
      size_t nb = n * sizeof(unsigned int);
      for (size_t k = 0; k < nb; k++) {
        if (pa[k] != pb[k]) { r.memcmp_bytes_diff = (long long)k; break; }
      }
    }
  }
  r.ms = now_ms() - t0;
  return r;
}

static std::vector<unsigned int> build_expected(unsigned long long n, unsigned int seed) {
  std::vector<unsigned int> v(n);
  for (unsigned long long i = 0; i < n; i++) v[i] = pattern(i, seed);
  return v;
}

int main(int argc, char **argv) {
  std::string mode = "managed";
  unsigned long long bytes = 64ULL << 20;
  unsigned int seed = 12345;
  std::string flip_spec;
  std::string out_path;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--bytes" && i + 1 < argc) bytes = strtoull(argv[++i], nullptr, 10);
    else if (a == "--flip" && i + 1 < argc) flip_spec = argv[++i];
    else if (a == "--seed" && i + 1 < argc) seed = (unsigned int)strtoul(argv[++i], nullptr, 10);
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
  }
  if (bytes % 4 != 0) { fprintf(stderr, "bytes must be multiple of 4\n"); return 2; }

  std::vector<Flip> flips;
  {
    std::stringstream ss(flip_spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty()) continue;
      size_t c = tok.find(':');
      if (c == std::string::npos) { fprintf(stderr, "bad flip token: %s\n", tok.c_str()); return 2; }
      Flip f;
      f.off = strtoull(tok.substr(0, c).c_str(), nullptr, 10);
      f.bit = atoi(tok.substr(c + 1).c_str());
      if (f.off >= bytes || f.bit < 0 || f.bit > 7) { fprintf(stderr, "flip out of range\n"); return 2; }
      flips.push_back(f);
    }
  }

  const bool is_managed = (mode == "managed" || mode == "managed_prefetch_host" || mode == "managed_prefetch_roundtrip");
  const bool is_device = (mode == "device");
  const bool is_host_malloc = (mode == "host_malloc");
  const bool is_host_reg = (mode == "host_registered");
  if (!is_managed && !is_device && !is_host_malloc && !is_host_reg) {
    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
  }

  // ---- device attributes (use cudaDeviceGetAttribute; cudaDeviceProp lost fields in CUDA 13.5)
  int dev = 0;
  cudaSetDevice(dev);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  int ecc_enabled = -1, cma = -1, pma = -1, ua = -1, integrated = -1, can_map = -1, managed_mem = -1, pma_pt = -1;
  cudaDeviceGetAttribute(&ecc_enabled, cudaDevAttrEccEnabled, dev);
  cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, dev);
  cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, dev);
  cudaDeviceGetAttribute(&ua, cudaDevAttrUnifiedAddressing, dev);
  cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
  cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
  cudaDeviceGetAttribute(&managed_mem, cudaDevAttrManagedMemory, dev);
  cudaDeviceGetAttribute(&pma_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);

  const unsigned long long n = bytes / 4;

  // ---- allocate
  unsigned int *host_ptr = nullptr;   // CPU-accessible view
  unsigned int *dev_ptr = nullptr;    // pointer passed to kernels / cudaMemcpy
  unsigned long long kernel_seen_ptr = 0;
  int mem_type = -1;
  bool ptr_equal = false;
  std::string alloc_err = "none";
  double alloc_ms = 0;
  {
    double t0 = now_ms();
    cudaError_t e = cudaSuccess;
    if (is_managed) {
      e = cudaMallocManaged((void **)&host_ptr, bytes);
      if (e == cudaSuccess) {
        dev_ptr = host_ptr;
        cudaPointerAttributes pattr;
        if (cudaPointerGetAttributes(&pattr, host_ptr) == cudaSuccess) mem_type = (int)pattr.type;
        ptr_equal = ((const void *)host_ptr == (const void *)dev_ptr);
        // prove the device sees the same numeric address
        unsigned long long *d_seen = nullptr;
        if (cudaMallocManaged((void **)&d_seen, sizeof(unsigned long long)) == cudaSuccess) {
          record_ptr_kernel<<<1, 1>>>(d_seen, dev_ptr);
          cudaDeviceSynchronize();
          kernel_seen_ptr = *d_seen;
          cudaFree(d_seen);
        }
        cudaGetLastError(); // clear any sticky error from ptr check
      }
    } else if (is_device) {
      e = cudaMalloc((void **)&dev_ptr, bytes);
      if (e == cudaSuccess) {
        cudaPointerAttributes pattr;
        if (cudaPointerGetAttributes(&pattr, dev_ptr) == cudaSuccess) mem_type = (int)pattr.type;
        e = cudaMallocHost((void **)&host_ptr, bytes);
      }
    } else if (is_host_malloc) {
      // aligned ordinary heap memory (64-byte alignment), NOT registered with CUDA
      void *p = nullptr;
      if (posix_memalign(&p, 64, bytes) != 0) e = cudaErrorMemoryAllocation;
      host_ptr = (unsigned int *)p;
      dev_ptr = host_ptr;
      mem_type = -2; // plain malloc
      ptr_equal = true;
    } else if (is_host_reg) {
      e = cudaHostAlloc((void **)&host_ptr, bytes, cudaHostAllocMapped);
      if (e == cudaSuccess) {
        dev_ptr = host_ptr;
        cudaPointerAttributes pattr;
        if (cudaPointerGetAttributes(&pattr, host_ptr) == cudaSuccess) mem_type = (int)pattr.type;
        ptr_equal = true;
      }
    }
    alloc_ms = now_ms() - t0;
    if (e != cudaSuccess) alloc_err = errstr(e);
  }

  struct PrefetchInfo {
    double to_host_ms = 0, to_device_ms = 0;
    cudaError_t err_to_host = cudaSuccess, err_to_device = cudaSuccess;
  } pf;

  // ---- fill (GPU write) / CPU fill for host modes
  double fill_ms = 0;
  cudaError_t err_fill = cudaSuccess, err_after_fill = cudaSuccess;
  cudaError_t err_verify_before = cudaSuccess, err_sync_before = cudaSuccess;
  unsigned long long base_gpu_mis = 0, base_gpu_first = ~0ULL, base_gpu_xor = 0, base_gpu_sum = 0;
  unsigned long long base_cpu_mis = 0;

  if (alloc_err == "none") {
    double t0 = now_ms();
    if (is_device) {
      fill_pattern_kernel<<<grid_for(n), kThreads>>>(dev_ptr, n, seed);
      err_fill = cudaGetLastError();
      if (err_fill == cudaSuccess) err_fill = cudaDeviceSynchronize();
      cudaMemcpy(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost);
    } else if (is_host_malloc || is_host_reg) {
      for (unsigned long long i = 0; i < n; i++) host_ptr[i] = pattern(i, seed);
      cudaDeviceSynchronize();
    } else { // managed
      fill_pattern_kernel<<<grid_for(n), kThreads>>>(host_ptr, n, seed);
      err_fill = cudaGetLastError();
      if (err_fill == cudaSuccess) err_fill = cudaDeviceSynchronize();
    }
    err_after_fill = cudaGetLastError();
    fill_ms = now_ms() - t0;

    // baseline GPU verify (0 mismatches expected)
    VerifyResult bv = gpu_verify((const unsigned int *)dev_ptr, n, seed);
    err_verify_before = cudaGetLastError();
    err_sync_before = bv.err_sync;
    base_gpu_mis = bv.mismatches;
    base_gpu_first = bv.first_bad;
    base_gpu_xor = bv.xor_sum;
    base_gpu_sum = bv.sum;

    // baseline CPU verify
    {
      std::vector<unsigned int> exp;
      if (bytes <= (512ULL << 20)) {
        exp = build_expected(n, seed);
      }
      CpuVerify cv = cpu_verify(host_ptr, n, seed, exp.empty() ? nullptr : &exp);
      base_cpu_mis = cv.mismatches;
    }
  }

  // ---- optional prefetch-to-host before the flip
  if (alloc_err == "none" && mode == "managed_prefetch_host") {
    cudaMemLocation loc; loc.type = cudaMemLocationTypeHost; loc.id = 0;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    pf.err_to_host = cudaMemPrefetchAsync(host_ptr, bytes, loc, 0, 0);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    pf.to_host_ms = ms;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }

  // ---- range attributes right before the flip (managed only)
  int last_prefetch_loc = -1, accessed_by_mask = -1;
  cudaError_t err_range_loc = cudaSuccess, err_range_mask = cudaSuccess;
  if (alloc_err == "none" && is_managed) {
    int v = -1;
    err_range_loc = cudaMemRangeGetAttribute(&v, sizeof(v), cudaMemRangeAttributeLastPrefetchLocation, host_ptr, bytes);
    if (err_range_loc == cudaSuccess) last_prefetch_loc = v;
    unsigned int mask = 0;
    err_range_mask = cudaMemRangeGetAttribute(&mask, sizeof(mask), cudaMemRangeAttributeAccessedBy, host_ptr, bytes);
    if (err_range_mask == cudaSuccess) accessed_by_mask = (int)mask;
  }

  // ---- flip bits on the CPU through the coherent/direct pointer (or via host staging for device mode)
  double flip_ms = 0;
  cudaError_t err_flip = cudaSuccess;
  if (alloc_err == "none") {
    double t0 = now_ms();
    for (const Flip &f : flips) {
      if (is_device) {
        // host_ptr holds a D2H copy of device memory; flip there and copy the whole buffer back
      }
      host_ptr[f.off / 4] ^= (1u << f.bit);
    }
    if (is_device) {
      err_flip = cudaMemcpy(dev_ptr, host_ptr, bytes, cudaMemcpyHostToDevice);
    }
    __sync_synchronize();
    flip_ms = now_ms() - t0;
  }

  // ---- optional prefetch back to device after the flip
  if (alloc_err == "none" && mode == "managed_prefetch_roundtrip") {
    cudaMemLocation loc; loc.type = cudaMemLocationTypeDevice; loc.id = dev;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    pf.err_to_device = cudaMemPrefetchAsync(host_ptr, bytes, loc, 0, 0);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    pf.to_device_ms = ms;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }

  // ---- GPU verify after the flip
  cudaError_t err_after_flip = cudaGetLastError();
  VerifyResult av;
  cudaError_t err_verify_after = cudaSuccess;
  double verify_after_ms = 0;
  if (alloc_err == "none") {
    av = gpu_verify((const unsigned int *)dev_ptr, n, seed);
    verify_after_ms = av.ms;
    err_verify_after = cudaGetLastError();
  }
  cudaError_t err_sync_after = err_verify_after;
  if (av.err_sync != cudaSuccess) err_sync_after = av.err_sync;
  else err_sync_after = cudaDeviceSynchronize();

  // ---- CPU verify after the flip
  CpuVerify cav;
  if (alloc_err == "none") {
    if (is_device) cudaMemcpy(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost);
    std::vector<unsigned int> exp;
    if (bytes <= (512ULL << 20)) {
      exp = build_expected(n, seed);
    }
    cav = cpu_verify(host_ptr, n, seed, exp.empty() ? nullptr : &exp);
  }

  // ---- emit JSON
  std::ostringstream j;
  j << "{\n";
  j << "  \"mode\": \"" << mode << "\",\n";
  j << "  \"bytes\": " << bytes << ",\n";
  j << "  \"seed\": " << seed << ",\n";
  j << "  \"alloc_ms\": " << alloc_ms << ",\n";
  j << "  \"alloc_err\": \"" << esc(alloc_err) << "\",\n";
  j << "  \"device\": {\"name\": \"" << esc(prop.name) << "\", \"cc_major\": " << prop.major
    << ", \"cc_minor\": " << prop.minor << ", \"ecc_enabled\": " << ecc_enabled
    << ", \"concurrentManagedAccess\": " << cma << ", \"pageableMemoryAccess\": " << pma
    << ", \"pageableMemoryAccessUsesHostPageTables\": " << pma_pt
    << ", \"unifiedAddressing\": " << ua << ", \"integrated\": " << integrated
    << ", \"canMapHostMemory\": " << can_map << ", \"managedMemory\": " << managed_mem << "},\n";
  j << "  \"ptr\": {\"hostPtr\": \"" << ptrstr(host_ptr) << "\", \"devicePtr\": \"" << ptrstr(dev_ptr)
    << "\", \"equal\": " << (ptr_equal ? "true" : "false")
    << ", \"kernel_seen_ptr\": \"" << ptrstr((const void *)(uintptr_t)kernel_seen_ptr) << "\""
    << ", \"mem_type\": " << mem_type << "},\n";
  j << "  \"flip_spec\": [";
  for (size_t i = 0; i < flips.size(); i++) {
    if (i) j << ", ";
    j << "[" << flips[i].off << ", " << flips[i].bit << "]";
  }
  j << "],\n";
  unsigned long long expected_words = 0;
  {
    std::vector<unsigned long long> words;
    for (const Flip &f : flips) {
      unsigned long long w = f.off / 4;
      bool dup = false;
      for (auto x : words) if (x == w) { dup = true; break; }
      if (!dup) words.push_back(w);
    }
    expected_words = words.size();
  }
  j << "  \"expected_mismatch_words\": " << expected_words << ",\n";
  j << "  \"fill\": {\"ms\": " << fill_ms << ", \"err\": \"" << esc(errstr(err_fill)) << "\", \"getlast\": \"" << esc(errstr(err_after_fill)) << "\"},\n";
  j << "  \"baseline\": {\"gpu_mismatches\": " << base_gpu_mis << ", \"gpu_first_bad\": " << base_gpu_first
    << ", \"gpu_checksum_xor\": " << base_gpu_xor << ", \"gpu_checksum_sum\": " << base_gpu_sum
    << ", \"cpu_mismatches\": " << base_cpu_mis
    << ", \"verify_err\": \"" << esc(errstr(err_verify_before)) << "\", \"sync_err\": \"" << esc(errstr(err_sync_before)) << "\"},\n";
  j << "  \"prefetch\": {\"to_host_ms\": " << pf.to_host_ms << ", \"to_host_err\": \"" << esc(errstr(pf.err_to_host))
    << "\", \"to_device_ms\": " << pf.to_device_ms << ", \"to_device_err\": \"" << esc(errstr(pf.err_to_device)) << "\"},\n";
  j << "  \"range_attrs\": {\"last_prefetch_location\": " << last_prefetch_loc
    << ", \"accessed_by_mask\": " << accessed_by_mask
    << ", \"loc_err\": \"" << esc(errstr(err_range_loc)) << "\", \"mask_err\": \"" << esc(errstr(err_range_mask)) << "\"},\n";
  j << "  \"flip\": {\"ms\": " << flip_ms << ", \"err\": \"" << esc(errstr(err_flip)) << "\", \"getlast_after_flip\": \"" << esc(errstr(err_after_flip)) << "\"},\n";
  j << "  \"after_flip\": {\"gpu_mismatches\": " << av.mismatches << ", \"gpu_first_bad\": " << av.first_bad
    << ", \"gpu_checksum_xor\": " << av.xor_sum << ", \"gpu_checksum_sum\": " << av.sum
    << ", \"gpu_verify_ms\": " << verify_after_ms
    << ", \"cpu_mismatches\": " << cav.mismatches << ", \"cpu_first_bad\": " << cav.first_bad
    << ", \"cpu_memcmp_bytes_diff\": " << cav.memcmp_bytes_diff << ", \"cpu_verify_ms\": " << cav.ms
    << ", \"verify_err\": \"" << esc(errstr(err_verify_after)) << "\", \"sync_err\": \"" << esc(errstr(err_sync_after)) << "\"}\n";
  j << "}\n";
  std::string out = j.str();
  if (!out_path.empty()) {
    std::ofstream f(out_path);
    f << out;
  }
  fputs(out.c_str(), stdout);

  // ---- cleanup
  if (alloc_err == "none") {
    if (is_managed) cudaFree(host_ptr);
    else if (is_device) { cudaFree(dev_ptr); cudaFreeHost(host_ptr); }
    else if (is_host_malloc) free(host_ptr);
    else if (is_host_reg) cudaFreeHost(host_ptr);
  }
  cudaDeviceReset();
  return 0;
}
