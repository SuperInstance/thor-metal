// ulp_cert.cu — measured ULP envelope certificate for a real Dory2-4B-NVFP4 GEMM (q_proj_L0 N=512 K=3072).
// Built on the validated dory2_gemm harness (~/fleet-handoff/data/nvfp4-gemm-dory2/dory2_gemm.cu).
// Anchors: CPU FP64 accumulation of the SAME dequantized NVFP4 codes ("arithmetic") and of the
// original unquantized seeded activations x dequantized weights ("end_to_end").
// Precisions: FP32 (cublasSgemm, f32 out; cuBLASLt f32-compute f16 out), FP8-E4M3 (cuBLASLt, scalar
// power-of-two per-tensor scales, f16/f32 out), NVFP4 (cuBLASLt VEC16_UE4M3, f16 out; f32 attempted).
// Axes: ULP vs FP64, batch (M), run-to-run, memory placement (device / managed / managed+prefetch).
// Build: nvcc -O3 -arch=sm_110a -std=c++17 -fopenmp -o ulp_cert ulp_cert.cu -lcublasLt -lcublas
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e_),__FILE__,__LINE__);exit(1);} } while(0)
#define CHECK_LT(x) do { cublasStatus_t s_=(x); if(s_!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cublasLt %s -> %d at %d\n",#x,(int)s_,__LINE__);exit(1);} } while(0)

static double read_loadavg(){ FILE* f=fopen("/proc/loadavg","r"); if(!f)return -1; double l=-1; if(fscanf(f,"%lf",&l)!=1)l=-1; fclose(f); return l; }
static long read_gpu_freq_khz(){ FILE* f=fopen("/sys/class/devfreq/gpu-gpc-0/cur_freq","r"); if(!f)return -1; long v=-1; if(fscanf(f,"%ld",&v)!=1)v=-1; fclose(f); return v; }

static const float kE2M1[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
static float dec4f(uint8_t c){ float v=kE2M1[c&7]; return (c&8)?-v:v; }
static uint8_t e2m1_encode(float v){ uint8_t sign=v<0?8:0; float a=fabsf(v); static const float mid[7]={.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f}; uint8_t code=7; for(int i=6;i>=0;--i) if(a<mid[i]) code=(uint8_t)i; return sign|code; }
static uint8_t e4m3_encode_pos(float v){ __nv_fp8_storage_t s=__nv_cvt_float_to_fp8(v,__NV_SATFINITE,__NV_E4M3); return (uint8_t)(s&0x7f); }
static float e4m3_decode(uint8_t b){ return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b,__NV_E4M3)); }

static void block_scales(const std::vector<float>& plain,int64_t R,int64_t S,std::vector<uint8_t>& out){
  int64_t Rp=(R+127)/128*128; out.assign((size_t)Rp*S,0); int64_t D=S/4;
  for(int64_t r=0;r<R;++r) for(int64_t s=0;s<S;++s){
    int64_t a=r/128,b=(r%128)/32,c=r%32,d=s/4,e=s%4;
    out[(a*D+d)*512+16*c+4*b+e]=e4m3_encode_pos(plain[(size_t)r*S+s]);
  }
}

struct Operand { int64_t R=0,K=0; std::vector<uint8_t> packed, blocked; std::vector<float> scale_plain; };
static Operand quantize_rows(const std::vector<float>& h,int64_t R,int64_t K){
  Operand o; o.R=R; o.K=K; o.packed.assign((size_t)R*K/2,0); o.scale_plain.resize((size_t)R*K/16);
  for(int64_t r=0;r<R;++r) for(int64_t b=0;b<K/16;++b){
    float amax=0; for(int j=0;j<16;++j){ float v=fabsf(h[(size_t)r*K+b*16+j]); if(v>amax)amax=v; }
    float dec;
    if(amax==0){ dec=1.f; } else { uint8_t enc=e4m3_encode_pos(amax/6.f); dec=e4m3_decode(enc); if(dec==0) dec=e4m3_decode(1); }
    o.scale_plain[(size_t)r*(K/16)+b]=dec;
    for(int j=0;j<16;++j){ int64_t k=b*16+j; uint8_t code=e2m1_encode(h[(size_t)r*K+k]/dec); size_t by=(size_t)r*(K/2)+k/2;
      if(k%2==0) o.packed[by]=(o.packed[by]&0xf0)|code; else o.packed[by]=(o.packed[by]&0x0f)|(code<<4); }
  }
  block_scales(o.scale_plain,R,K/16,o.blocked);
  return o;
}

static std::vector<uint8_t> read_file(const std::string& p){ FILE* f=fopen(p.c_str(),"rb"); if(!f){fprintf(stderr,"missing %s\n",p.c_str());exit(1);} fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET); std::vector<uint8_t> v(n); if(n&&fread(v.data(),1,n,f)!=(size_t)n){fprintf(stderr,"short read %s\n",p.c_str());exit(1);} fclose(f); return v; }

struct Weight { int64_t N=0,K=0; float gscale=1; std::vector<uint8_t> packed, blocked; std::vector<float> scale_plain; std::string name; };
static Weight load_weight(const std::string& dir){
  Weight w; w.name=dir;
  std::vector<uint8_t> meta=read_file(dir+"/meta.json"); meta.push_back(0);
  const char* s=(const char*)meta.data(); const char* p;
  p=strstr(s,"\"N\":"); w.N=strtoll(p+4,nullptr,10);
  p=strstr(s,"\"K\":"); w.K=strtoll(p+4,nullptr,10);
  p=strstr(s,"\"global_scale\":"); w.gscale=strtof(p+15,nullptr);
  w.packed=read_file(dir+"/packed.u8");
  std::vector<uint8_t> sp=read_file(dir+"/scale_plain.f32");
  w.scale_plain.resize(sp.size()/4); memcpy(w.scale_plain.data(),sp.data(),sp.size());
  if((int64_t)w.packed.size()!=w.N*w.K/2 || (int64_t)w.scale_plain.size()!=w.N*w.K/16){ fprintf(stderr,"shape mismatch in %s\n",dir.c_str()); exit(1); }
  block_scales(w.scale_plain,w.N,w.K/16,w.blocked);
  return w;
}

struct Ctx {
  cublasLtHandle_t lt=nullptr; cublasHandle_t cb=nullptr; void* ws=nullptr; size_t ws_size=256ull<<20; int dev=0;
  Ctx(){ CHECK_LT(cublasLtCreate(&lt)); if(cublasCreate(&cb)!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cublasCreate failed\n");exit(1);} CHECK_CUDA(cudaMalloc(&ws,ws_size)); cudaGetDevice(&dev); }
  ~Ctx(){ cublasDestroy(cb); cublasLtDestroy(lt); cudaFree(ws); }
};

// ---------- host dequantization of the SAME NVFP4 codes ----------
static void dequant_W_host(const Weight& W, std::vector<float>& Wf, std::vector<double>& WT){
  int64_t N=W.N,K=W.K; Wf.resize((size_t)N*K); WT.assign((size_t)K*N,0.0);
  for(int64_t n=0;n<N;++n){
    const uint8_t* row=W.packed.data()+(size_t)n*(K/2);
    const float* sc=W.scale_plain.data()+(size_t)n*(K/16);
    for(int64_t k=0;k<K;++k){
      uint8_t byte=row[k/2]; uint8_t code=(k%2==0)?(byte&0xf):(byte>>4);
      float v=dec4f(code)*sc[k/16]*W.gscale;
      Wf[(size_t)n*K+k]=v; WT[(size_t)k*N+n]=(double)v;
    }
  }
}
static void dequant_A_host(const Operand& A, int64_t M, std::vector<float>& Af){
  int64_t K=A.K; Af.resize((size_t)M*K);
  for(int64_t m=0;m<M;++m){
    const uint8_t* row=A.packed.data()+(size_t)m*(K/2);
    const float* sc=A.scale_plain.data()+(size_t)m*(K/16);
    for(int64_t k=0;k<K;++k){
      uint8_t byte=row[k/2]; uint8_t code=(k%2==0)?(byte&0xf):(byte>>4);
      Af[(size_t)m*K+k]=dec4f(code)*sc[k/16]; // activation global scale = 1
    }
  }
}

// CPU FP64 accumulation; WT is (K,N) row-major; deterministic (parallel over m only, k ascending)
static void cpu_gemm64(const float* A, const double* WT, double* C, int64_t M, int64_t N, int64_t K){
#pragma omp parallel for schedule(static)
  for(int64_t m=0;m<M;++m){
    double* c=C+(size_t)m*N;
    for(int64_t n=0;n<N;++n) c[n]=0.0;
    const float* a=A+(size_t)m*K;
    for(int64_t k=0;k<K;++k){
      const double av=(double)a[k];
      const double* w=WT+(size_t)k*N;
      for(int64_t n=0;n<N;++n) c[n]+=av*w[n];
    }
  }
}

// ---------- ULP ----------
// spacing of format with mant_bits significand bits (10=FP16, 23=FP32) at |x|
static double ulp_spacing(double x,int mant_bits){
  if(x==0) return 0;
  int e; frexp(x,&e); e-=1; // 2^e <= |x| < 2^(e+1)
  int emin=(mant_bits==10)?-14:-126;
  if(e<emin) e=emin; // subnormal spacing 2^(emin-mant_bits)
  return ldexp(1.0,e-mant_bits);
}

struct UStats { double max_ulp=0, rms_ulp=0, max_abs=0, max_rel=0, max_ulp_sig=0, rms_ulp_sig=0; long long zero_ref=0, n=0, sig_n=0; };
static UStats ulp_stats(const std::vector<double>& got,const std::vector<double>& ref,int mb){
  UStats u; u.n=(long long)ref.size();
  double refmax=0; for(double r:ref){ double a=fabs(r); if(a>refmax)refmax=a; }
  double thr=0.01*refmax; double sse=0, sse_sig=0; long long used=0;
  for(size_t i=0;i<ref.size();++i){
    double r=ref[i], g=got[i]; double d=fabs(g-r);
    if(d>u.max_abs)u.max_abs=d;
    if(d>0 && fabs(r)>0){ double rel=d/fabs(r); if(rel>u.max_rel)u.max_rel=rel; }
    if(r==0){ u.zero_ref++; continue; }
    double ue=d/ulp_spacing(r,mb);
    if(ue>u.max_ulp)u.max_ulp=ue;
    sse+=ue*ue; ++used;
    if(fabs(r)>=thr){ sse_sig+=ue*ue; u.sig_n++; if(ue>u.max_ulp_sig)u.max_ulp_sig=ue; }
  }
  if(used>0) u.rms_ulp=sqrt(sse/(double)used);
  if(u.sig_n>0) u.rms_ulp_sig=sqrt(sse_sig/(double)u.sig_n);
  return u;
}

// ---------- GPU output container ----------
struct GOut { bool ok=false; int fmt=16; int64_t M=0,N=0; std::vector<uint32_t> bits; };
static double gdec(const GOut& o,size_t i){
  if(o.fmt==16){ uint16_t b=(uint16_t)o.bits[i]; __half h; memcpy(&h,&b,2); return (double)__half2float(h); }
  float f; uint32_t b=o.bits[i]; memcpy(&f,&b,4); return (double)f;
}
static std::vector<double> to_doubles(const GOut& o){ std::vector<double> v(o.bits.size()); for(size_t i=0;i<v.size();++i) v[i]=gdec(o,i); return v; }
static GOut fetch_out(void* dD,int64_t M,int64_t N,int fmt,bool ok){
  GOut o; o.ok=ok; o.fmt=fmt; o.M=M; o.N=N; if(!ok) return o;
  o.bits.resize((size_t)M*N);
  if(fmt==16){ std::vector<uint16_t> tmp((size_t)M*N); CHECK_CUDA(cudaMemcpy(tmp.data(),dD,tmp.size()*2,cudaMemcpyDeviceToHost));
    for(int64_t n=0;n<N;++n) for(int64_t m=0;m<M;++m) o.bits[(size_t)m*N+n]=tmp[(size_t)m+(size_t)n*M];
  } else { std::vector<uint32_t> tmp((size_t)M*N); CHECK_CUDA(cudaMemcpy(tmp.data(),dD,tmp.size()*4,cudaMemcpyDeviceToHost));
    for(int64_t n=0;n<N;++n) for(int64_t m=0;m<M;++m) o.bits[(size_t)m*N+n]=tmp[(size_t)m+(size_t)n*M];
  }
  return o;
}

static void* alloc_input(size_t bytes,const void* src,int placement,bool prefetch,int dev){
  void* p=nullptr;
  if(placement==0){ CHECK_CUDA(cudaMalloc(&p,bytes)); CHECK_CUDA(cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice)); }
  else {
    CHECK_CUDA(cudaMallocManaged(&p,bytes));
    memcpy(p,src,bytes); // CPU first-touch
    if(prefetch){ cudaMemLocation loc; loc.type=cudaMemLocationTypeDevice; loc.id=dev;
      CHECK_CUDA(cudaMemPrefetchAsync(p,bytes,loc,0,0)); CHECK_CUDA(cudaDeviceSynchronize()); }
  }
  return p;
}

// ---------- FP32: cublasSgemm, FP32 out ----------
static GOut run_fp32_f32(Ctx& c,int64_t M,int64_t N,int64_t K,const std::vector<float>& hA,const std::vector<float>& hB,int placement,bool prefetch){
  GOut o; o.fmt=32;
  void* dA=alloc_input((size_t)M*K*4,hA.data(),placement,prefetch,c.dev);
  void* dB=alloc_input((size_t)N*K*4,hB.data(),placement,prefetch,c.dev);
  float* dD=nullptr; CHECK_CUDA(cudaMalloc(&dD,(size_t)M*N*4));
  float al=1.f,be=0.f;
  cublasStatus_t st=cublasSgemm(c.cb,CUBLAS_OP_T,CUBLAS_OP_N,(int)N,(int)M,(int)K,&al,(const float*)dB,(int)K,(const float*)dA,(int)K,&be,dD,(int)N);
  CHECK_CUDA(cudaDeviceSynchronize());
  // cublasSgemm here is m=N,n=M,ldc=N col-major => device linear order is our (M,N) ROW-major
  o.ok=(st==CUBLAS_STATUS_SUCCESS); o.fmt=32; o.M=M; o.N=N;
  if(o.ok){ o.bits.resize((size_t)M*N); std::vector<uint32_t> tmp((size_t)M*N);
    CHECK_CUDA(cudaMemcpy(tmp.data(),dD,tmp.size()*4,cudaMemcpyDeviceToHost));
    for(size_t i=0;i<tmp.size();++i) o.bits[i]=tmp[i]; }
  cudaFree(dA); cudaFree(dB); cudaFree(dD); return o;
}

// ---------- FP32 compute -> FP16 out via cuBLASLt ----------
static GOut run_fp32_f16(Ctx& c,int64_t M,int64_t N,int64_t K,const std::vector<float>& hA,const std::vector<float>& hB,int placement,bool prefetch){
  GOut o; o.fmt=16;
  void* dA=alloc_input((size_t)M*K*4,hA.data(),placement,prefetch,c.dev);
  void* dB=alloc_input((size_t)N*K*4,hB.data(),placement,prefetch,c.dev);
  __half* dD=nullptr; CHECK_CUDA(cudaMalloc(&dD,(size_t)M*N*2));
  cublasLtMatmulDesc_t op; CHECK_LT(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tA=CUBLAS_OP_T,tN=CUBLAS_OP_N;
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&tA,sizeof(tA)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tN,sizeof(tN)));
  cublasLtMatrixLayout_t la,lb,lc;
  CHECK_LT(cublasLtMatrixLayoutCreate(&la,CUDA_R_32F,K,M,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&lb,CUDA_R_32F,K,N,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&lc,CUDA_R_16F,M,N,M));
  cublasLtMatmulPreference_t pref; CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
  CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&c.ws_size,sizeof(c.ws_size)));
  cublasLtMatmulHeuristicResult_t res[8]; int found=0;
  cublasStatus_t st=cublasLtMatmulAlgoGetHeuristic(c.lt,op,la,lb,lc,lc,pref,8,res,&found);
  cublasLtMatmulPreferenceDestroy(pref);
  bool ok=false;
  if(st==CUBLAS_STATUS_SUCCESS&&found>0){ float al=1.f,be=0.f;
    st=cublasLtMatmul(c.lt,op,&al,dA,la,dB,lb,&be,dD,lc,dD,lc,&res[0].algo,c.ws,c.ws_size,0);
    CHECK_CUDA(cudaDeviceSynchronize()); ok=(st==CUBLAS_STATUS_SUCCESS);
  }
  o=fetch_out(dD,M,N,16,ok);
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
  cudaFree(dA); cudaFree(dB); cudaFree(dD); return o;
}

// ---------- FP8 E4M3 with scalar power-of-two per-tensor scales ----------
static void quant_host_fp8(const float* h,size_t n,std::vector<uint8_t>& e,float& inv_scale){
  float amax=0; for(size_t i=0;i<n;++i){ float a=fabsf(h[i]); if(a>amax)amax=a; }
  float s=1.f;
  if(amax>0){ int ex=(int)floorf(log2f(448.f/amax)); s=ldexpf(1.f,ex); if(!(s>0)||!isfinite(s)) s=1.f; }
  e.resize(n);
  for(size_t i=0;i<n;++i) e[i]=(uint8_t)__nv_cvt_float_to_fp8(h[i]*s,__NV_SATFINITE,__NV_E4M3);
  inv_scale=1.f/s;
}
static GOut run_fp8(Ctx& c,int64_t M,int64_t N,int64_t K,const std::vector<uint8_t>& hA8,float invA,
                    const std::vector<uint8_t>& hB8,float invB,int fmt,int placement,bool prefetch){
  GOut o; o.fmt=fmt;
  void* dA=alloc_input((size_t)M*K,hA8.data(),placement,prefetch,c.dev);
  void* dB=alloc_input((size_t)N*K,hB8.data(),placement,prefetch,c.dev);
  float* dSA=(float*)alloc_input(4,&invA,placement,prefetch,c.dev);
  float* dSB=(float*)alloc_input(4,&invB,placement,prefetch,c.dev);
  void* dD=nullptr; size_t esz=(fmt==16)?2:4; CHECK_CUDA(cudaMalloc(&dD,(size_t)M*N*esz));
  cublasLtMatmulDesc_t op; CHECK_LT(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tA=CUBLAS_OP_T,tN=CUBLAS_OP_N;
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&tA,sizeof(tA)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tN,sizeof(tN)));
  int32_t sm=(int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&dSA,sizeof(dSA)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&dSB,sizeof(dSB)));
  cublasLtMatrixLayout_t la,lb,lc;
  CHECK_LT(cublasLtMatrixLayoutCreate(&la,CUDA_R_8F_E4M3,K,M,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&lb,CUDA_R_8F_E4M3,K,N,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&lc,fmt==16?CUDA_R_16F:CUDA_R_32F,M,N,M));
  cublasLtMatmulPreference_t pref; CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
  CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&c.ws_size,sizeof(c.ws_size)));
  cublasLtMatmulHeuristicResult_t res[8]; int found=0;
  cublasStatus_t st=cublasLtMatmulAlgoGetHeuristic(c.lt,op,la,lb,lc,lc,pref,8,res,&found);
  cublasLtMatmulPreferenceDestroy(pref);
  bool ok=false;
  if(st==CUBLAS_STATUS_SUCCESS&&found>0){ float al=1.f,be=0.f;
    st=cublasLtMatmul(c.lt,op,&al,dA,la,dB,lb,&be,dD,lc,dD,lc,&res[0].algo,c.ws,c.ws_size,0);
    CHECK_CUDA(cudaDeviceSynchronize()); ok=(st==CUBLAS_STATUS_SUCCESS);
  }
  o=fetch_out(dD,M,N,fmt,ok);
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
  cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); cudaFree(dD); return o;
}

// ---------- NVFP4 (existing validated path), fmt 16 or 32 ----------
static GOut run_nvfp4(Ctx& c,int64_t M,int64_t N,int64_t K,
                      const std::vector<uint8_t>& Ap,const std::vector<uint8_t>& As,
                      const std::vector<uint8_t>& Bp,const std::vector<uint8_t>& Bs,
                      float alpha,int fmt,int placement,bool prefetch){
  GOut o; o.fmt=fmt;
  void* dA=alloc_input(Ap.size(),Ap.data(),placement,prefetch,c.dev);
  void* dAs=alloc_input(As.size(),As.data(),placement,prefetch,c.dev);
  void* dB=alloc_input(Bp.size(),Bp.data(),placement,prefetch,c.dev);
  void* dBs=alloc_input(Bs.size(),Bs.data(),placement,prefetch,c.dev);
  void* dD=nullptr; size_t esz=(fmt==16)?2:4; CHECK_CUDA(cudaMalloc(&dD,(size_t)M*N*esz));
  cublasLtMatmulDesc_t op; CHECK_LT(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tA=CUBLAS_OP_T,tN=CUBLAS_OP_N;
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&tA,sizeof(tA)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tN,sizeof(tN)));
  int32_t sm=(int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&dAs,sizeof(dAs)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&dBs,sizeof(dBs)));
  cublasLtMatrixLayout_t la,lb,lc;
  CHECK_LT(cublasLtMatrixLayoutCreate(&la,CUDA_R_4F_E2M1,K,M,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&lb,CUDA_R_4F_E2M1,K,N,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&lc,fmt==16?CUDA_R_16F:CUDA_R_32F,M,N,M));
  cublasLtMatmulPreference_t pref; CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
  CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&c.ws_size,sizeof(c.ws_size)));
  cublasLtMatmulHeuristicResult_t res[8]; int found=0;
  cublasStatus_t st=cublasLtMatmulAlgoGetHeuristic(c.lt,op,la,lb,lc,lc,pref,8,res,&found);
  cublasLtMatmulPreferenceDestroy(pref);
  bool ok=false;
  if(st==CUBLAS_STATUS_SUCCESS&&found>0){ float be=0.f;
    st=cublasLtMatmul(c.lt,op,&alpha,dA,la,dB,lb,&be,dD,lc,dD,lc,&res[0].algo,c.ws,c.ws_size,0);
    CHECK_CUDA(cudaDeviceSynchronize()); ok=(st==CUBLAS_STATUS_SUCCESS);
  }
  o=fetch_out(dD,M,N,fmt,ok);
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
  cudaFree(dA); cudaFree(dAs); cudaFree(dB); cudaFree(dBs); cudaFree(dD); return o;
}

static std::vector<float> make_acts(int64_t M,int64_t K,unsigned seed){
  std::vector<float> h((size_t)M*K); srand(seed);
  for(size_t i=0;i<h.size();++i) h[i]=((float)rand()/RAND_MAX-0.5f)*2.f;
  return h;
}

struct Cfg { const char* prec; const char* fmt; };

int main(int argc,char** argv){
  if(argc<2){ fprintf(stderr,"usage: ulp_cert <weightdir>\n"); return 2; }
  std::string dir=argv[1];
  int dev=0; cudaDeviceProp prop; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop,dev);
  printf("# device=%s cc=%d.%d SMPs=%d cublasLt=%zu cuda=%d omp_threads=%d load=%.2f freq_khz=%ld\n",
    prop.name,prop.major,prop.minor,prop.multiProcessorCount,cublasLtGetVersion(),CUDART_VERSION,omp_get_max_threads(),read_loadavg(),read_gpu_freq_khz());
  Weight W=load_weight(dir);
  int64_t N=W.N,K=W.K;
  printf("# weight=%s N=%ld K=%ld global_scale=%.6e\n",dir.c_str(),(long)N,(long)K,W.gscale);
  Ctx ctx;
  const int64_t Mmax=2048;
  std::vector<float> hA=make_acts(Mmax,K,1234);
  Operand A=quantize_rows(hA,Mmax,K);

  // host operands
  std::vector<float> Wf; std::vector<double> WT; dequant_W_host(W,Wf,WT);
  std::vector<float> Adeq; dequant_A_host(A,Mmax,Adeq);
  std::vector<uint8_t> Af8, Wf8; float invA=1,invB=1;
  quant_host_fp8(Adeq.data(),(size_t)Mmax*K,Af8,invA);
  quant_host_fp8(Wf.data(),(size_t)N*K,Wf8,invB);
  printf("# fp8_scales invA=%.6e (sA=%.6e) invB=%.6e (sB=%.6e)\n",invA,1.0/invA,invB,1.0/invB);

  // FP8-operand FP64 anchor: decode the exact FP8 operands the FP8 GEMM sees
  std::vector<float> Af8d((size_t)Mmax*K), Wf8d((size_t)N*K);
  for(size_t i=0;i<Af8d.size();++i) Af8d[i]=e4m3_decode(Af8[i])*invA;
  for(size_t i=0;i<Wf8d.size();++i) Wf8d[i]=e4m3_decode(Wf8[i])*invB;
  std::vector<double> WTf8((size_t)K*N);
  for(int64_t n=0;n<N;++n) for(int64_t k=0;k<K;++k) WTf8[(size_t)k*N+n]=(double)Wf8d[(size_t)n*K+k];

  const int64_t Ms[4]={1,128,512,2048};
  const int NM=4;

  // anchors per M
  std::vector<std::vector<double>> Tcodes(NM), Te2e(NM), Tfp8(NM);
  for(int mi=0;mi<NM;++mi){
    int64_t M=Ms[mi];
    Tcodes[mi].resize((size_t)M*N); Te2e[mi].resize((size_t)M*N); Tfp8[mi].resize((size_t)M*N);
    auto t0=std::chrono::steady_clock::now();
    cpu_gemm64(Adeq.data(),WT.data(),Tcodes[mi].data(),M,N,K);
    cpu_gemm64(hA.data(),WT.data(),Te2e[mi].data(),M,N,K);
    cpu_gemm64(Af8d.data(),WTf8.data(),Tfp8[mi].data(),M,N,K);
    double s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    double am=0,em=0; for(double v:Tcodes[mi]) if(fabs(v)>am) am=fabs(v); for(double v:Te2e[mi]) if(fabs(v)>em) em=fabs(v);
    printf("# anchor M=%ld cpu_fp64_3anchors_s=%.2f maxabs_codes=%.4e maxabs_e2e=%.4e load=%.2f\n",(long)M,s,am,em,read_loadavg());
  }

  // ---- generic config dispatch ----
  auto run_cfg=[&](int cfg,int mi,int placement,bool prefetch)->GOut{
    int64_t M=Ms[mi];
    switch(cfg){
      case 0: return run_fp32_f32(ctx,M,N,K,Adeq,Wf,placement,prefetch);
      case 1: return run_fp32_f16(ctx,M,N,K,Adeq,Wf,placement,prefetch);
      case 2: return run_fp8(ctx,M,N,K,Af8,invA,Wf8,invB,16,placement,prefetch);
      case 3: return run_fp8(ctx,M,N,K,Af8,invA,Wf8,invB,32,placement,prefetch);
      case 4: return run_nvfp4(ctx,M,N,K,A.packed,A.blocked,W.packed,W.blocked,W.gscale,16,placement,prefetch);
      default: return run_nvfp4(ctx,M,N,K,A.packed,A.blocked,W.packed,W.blocked,W.gscale,32,placement,prefetch);
    }
  };
  const int NCFG=6;
  const char* cprec[NCFG]={"fp32","fp32","fp8","fp8","nvfp4","nvfp4"};
  const char* cfmt[NCFG]={"fp32","fp16","fp16","fp32","fp16","fp32"};
  const int cmb[NCFG]={23,10,10,23,10,23};

  int inv_mi=2; // M=512 for placement / run-to-run

  for(int cfg=0;cfg<NCFG;++cfg){
    std::vector<GOut> outs(NM);
    for(int mi=0;mi<NM;++mi){
      int64_t M=Ms[mi];
      GOut o=run_cfg(cfg,mi,0,false); outs[mi]=o;
      if(!o.ok){ printf("EVAL,prec=%s,fmt=%s,M=%ld,N=%ld,K=%ld,ok=0,note=NOALGO_or_fail\n",cprec[cfg],cfmt[cfg],(long)M,(long)N,(long)K); continue; }
      std::vector<double> got=to_doubles(o);
      auto emit=[&](const char* anchor,const std::vector<double>& ref){
        UStats su=ulp_stats(got,ref,cmb[cfg]);
        printf("EVAL,prec=%s,fmt=%s,anchor=%s,M=%ld,N=%ld,K=%ld,n=%lld,sig_n=%lld,max_ulp=%.4f,max_ulp_sig=%.4f,rms_ulp=%.4f,rms_ulp_sig=%.4f,max_abs=%.4e,max_rel=%.4e,zero_refs=%lld,ok=1\n",
          cprec[cfg],cfmt[cfg],anchor,(long)M,(long)N,(long)K,su.n,su.sig_n,su.max_ulp,su.max_ulp_sig,su.rms_ulp,su.rms_ulp_sig,su.max_abs,su.max_rel,su.zero_ref);
      };
      if(cfg==2||cfg==3){
        emit("arithmetic",Tfp8[mi]);          // GPU vs FP64 on the exact FP8 operands (accumulation + output rounding)
        emit("fp8_input",Tcodes[mi]);         // adds FP8 re-quantization of the NVFP4-code operands
        emit("end_to_end",Te2e[mi]);          // adds activation NVFP4 quantization vs original FP32 activations
      } else {
        emit("arithmetic",Tcodes[mi]);        // GPU vs FP64 on the same dequantized NVFP4 codes
        emit("end_to_end",Te2e[mi]);          // adds activation NVFP4 quantization
      }
    }
    // batch invariance: prefix rows across M pairs (only where both ok)
    for(int i=0;i<NM;++i) for(int j=i+1;j<NM;++j){
      const GOut& a=outs[i]; const GOut& b=outs[j];
      if(!a.ok||!b.ok) continue;
      int64_t Mi=Ms[i]; size_t tot=0,same=0; double maxd=0;
      for(int64_t n=0;n<N;++n) for(int64_t m=0;m<Mi;++m){
        uint32_t x=a.bits[(size_t)m*N+n], y=b.bits[(size_t)m*N+n]; ++tot;
        if(x==y)++same; else { double d=fabs(gdec(a,(size_t)m*N+n)-gdec(b,(size_t)m*N+n)); if(d>maxd)maxd=d; }
      }
      printf("INV_BATCH,prec=%s,fmt=%s,M_a=%ld,M_b=%ld,same=%zu,tot=%zu,bits_identical=%d,maxdiff=%.4e\n",
        cprec[cfg],cfmt[cfg],(long)Mi,(long)Ms[j],same,tot,(same==tot)?1:0,maxd);
    }
    // run-to-run at M=512: 5 extra runs, compare to outs[inv_mi]
    if(outs[inv_mi].ok){
      const GOut& base=outs[inv_mi];
      for(int r=0;r<5;++r){
        GOut o=run_cfg(cfg,inv_mi,0,false);
        if(!o.ok){ printf("INV_RUN,prec=%s,fmt=%s,M=%ld,run=%d,ok=0\n",cprec[cfg],cfmt[cfg],(long)Ms[inv_mi],r); continue; }
        size_t same=0; for(size_t k=0;k<base.bits.size();++k) if(base.bits[k]==o.bits[k])++same;
        printf("INV_RUN,prec=%s,fmt=%s,M=%ld,run=%d,same=%zu,tot=%zu,bits_identical=%d\n",cprec[cfg],cfmt[cfg],(long)Ms[inv_mi],r,same,base.bits.size(),(same==base.bits.size())?1:0);
      }
      // memory placement at M=512
      for(int placement=1;placement<=2;++placement){
        GOut o=run_cfg(cfg,inv_mi,placement,placement==2);
        if(!o.ok){ printf("INV_MEM,prec=%s,fmt=%s,M=%ld,placement=%s,ok=0\n",cprec[cfg],cfmt[cfg],(long)Ms[inv_mi],placement==1?"managed":"managed_prefetch"); continue; }
        size_t same=0; double maxd=0;
        for(size_t k=0;k<base.bits.size();++k){ if(base.bits[k]==o.bits[k])++same; else { double d=fabs(gdec(base,k)-gdec(o,k)); if(d>maxd)maxd=d; } }
        printf("INV_MEM,prec=%s,fmt=%s,M=%ld,placement=%s,same=%zu,tot=%zu,bits_identical=%d,maxdiff=%.4e\n",
          cprec[cfg],cfmt[cfg],(long)Ms[inv_mi],placement==1?"managed":"managed_prefetch",same,base.bits.size(),(same==base.bits.size())?1:0,maxd);
      }
    }
  }
  printf("# done load=%.2f freq_khz=%ld\n",read_loadavg(),read_gpu_freq_khz());
  return 0;
}
