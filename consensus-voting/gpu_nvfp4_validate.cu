// dory2_gemm.cu — REAL Dory2.0-4B-NVFP4 checkpoint weights through cuBLASLt FP4 tensor cores on Thor.
// Zero-download experiment: weights extracted from ~/models/Dory2.0-4B-NVFP4 (extract_weights.py).
// Conventions inherited from the validated lt_fp4_bench (~/lm-wt/lab-fp4, Oct 31):
//   TN layout: D(M,N) = A(M,K) x B(K,N); A row-major (K-major), B col-major (K-major) = weights (N,K) row-major.
//   Scale layout: 128x4 tiles, idx=(a*(S/4)+d)*512+16*c+4*b+e, rows padded to 128 (empirically recovered,
//   cross-checked vs CUTLASS SfKMajorAtom). D = FP16, compute 32F. Global weight scale enters via alpha.
// Build: nvcc -O3 -arch=sm_110a -std=c++17 -o dory2_gemm dory2_gemm.cu -lcublasLt -lcublas
// Usage: dory2_gemm correctness <weightdir> [M]
//        dory2_gemm invariance  <weightdir>          (M sweep x batch-invariance flags, bit-compare)
//        dory2_gemm bench       <weightdir> [M]      (timed TFLOPS)
//        dory2_gemm managed     <weightdir> [M]      (device vs managed vs managed+prefetch, bit-compare)
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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
static uint8_t e2m1_encode(float v){ uint8_t sign=v<0?8:0; float a=fabsf(v); static const float mid[7]={.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f}; uint8_t code=7; for(int i=6;i>=0;--i) if(a<mid[i]) code=(uint8_t)i; return sign|code; }
static uint8_t e4m3_encode_pos(float v){ __nv_fp8_storage_t s=__nv_cvt_float_to_fp8(v,__NV_SATFINITE,__NV_E4M3); return (uint8_t)(s&0x7f); }
static float e4m3_decode(uint8_t b){ return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b,__NV_E4M3)); }

// blocked scale layout (validated in lt_fp4_scalemap + CUTLASS cross-check)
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
  const char* s=(const char*)meta.data();
  const char* p;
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

struct LtCtx { cublasLtHandle_t lt; void* ws=nullptr; size_t ws_size=256ull<<20;
  LtCtx(){ CHECK_LT(cublasLtCreate(&lt)); CHECK_CUDA(cudaMalloc(&ws,ws_size)); }
  ~LtCtx(){ cublasLtDestroy(lt); cudaFree(ws); } };

struct Resolved { cublasLtMatmulDesc_t op=nullptr; cublasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr; cublasLtMatmulAlgo_t algo{}; bool ok=false; };
static void resolved_destroy(Resolved& rg){ if(rg.op)cublasLtMatmulDescDestroy(rg.op); if(rg.la)cublasLtMatrixLayoutDestroy(rg.la); if(rg.lb)cublasLtMatrixLayoutDestroy(rg.lb); if(rg.lc)cublasLtMatrixLayoutDestroy(rg.lc); rg=Resolved{}; }

// bi_flag: -1 = leave unset (default UNSET); else cublasLtMatmulBatchInvarianceFlags_t value
static bool resolve(LtCtx& ctx,int64_t M,int64_t N,int64_t K,const void* dA,const void* dB,void* dD,
                    const void* sa,const void* sb,float alpha,int bi_flag,Resolved& rg){
  CHECK_LT(cublasLtMatmulDescCreate(&rg.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tA=CUBLAS_OP_T,tN=CUBLAS_OP_N;
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_TRANSA,&tA,sizeof(tA)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_TRANSB,&tN,sizeof(tN)));
  int32_t sm=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sa,sizeof(sa)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sb,sizeof(sb)));
  if(bi_flag>=0){ int32_t f=bi_flag; CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS,&f,sizeof(f))); }
  CHECK_LT(cublasLtMatrixLayoutCreate(&rg.la,CUDA_R_4F_E2M1,K,M,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&rg.lb,CUDA_R_4F_E2M1,K,N,K));
  CHECK_LT(cublasLtMatrixLayoutCreate(&rg.lc,CUDA_R_16F,M,N,M));
  cublasLtMatmulPreference_t pref; CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
  CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ctx.ws_size,sizeof(ctx.ws_size)));
  cublasLtMatmulHeuristicResult_t res[8]; int found=0;
  cublasStatus_t st=cublasLtMatmulAlgoGetHeuristic(ctx.lt,rg.op,rg.la,rg.lb,rg.lc,rg.lc,pref,8,res,&found);
  cublasLtMatmulPreferenceDestroy(pref);
  if(st!=CUBLAS_STATUS_SUCCESS||found==0) return false;
  rg.algo=res[0].algo;
  float beta=0.f;
  st=cublasLtMatmul(ctx.lt,rg.op,&alpha,dA,rg.la,dB,rg.lb,&beta,dD,rg.lc,dD,rg.lc,&rg.algo,ctx.ws,ctx.ws_size,0);
  if(st!=CUBLAS_STATUS_SUCCESS){ fprintf(stderr,"matmul exec failed %d (M=%ld)\n",(int)st,(long)M); return false; }
  rg.ok=true; return true;
}
static void exec(LtCtx& ctx,Resolved& rg,const void* A,const void* B,void* D,float alpha){
  float beta=0.f;
  CHECK_LT(cublasLtMatmul(ctx.lt,rg.op,&alpha,A,rg.la,B,rg.lb,&beta,D,rg.lc,D,rg.lc,&rg.algo,ctx.ws,ctx.ws_size,0));
}

__device__ float dec4(uint8_t c){ const float t[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f}; float v=t[c&7]; return (c&8)?-v:v; }
__global__ void dequant_f32(const uint8_t* packed,const float* sc,float* out,int64_t K){
  int64_t r=blockIdx.x; const uint8_t* row=packed+(size_t)r*(K/2); const float* s=sc+(size_t)r*(K/16); float* o=out+(size_t)r*K;
  for(int64_t k=threadIdx.x;k<K;k+=blockDim.x){ uint8_t byte=row[k/2]; uint8_t code=(k%2==0)?(byte&0xf):(byte>>4); o[k]=dec4(code)*s[k/16]; }
}

// FP32 reference from the SAME quantized codes (isolates tensor-core arithmetic).
// B scales include the checkpoint global scale; A global scale is 1.
static std::vector<float> reference_gemm(const Operand& A,const Weight& W,int64_t M){
  int64_t N=W.N,K=W.K;
  float *dAf,*dBf,*dRef; uint8_t *dAp,*dBp; float *dAsp,*dBsp;
  CHECK_CUDA(cudaMalloc(&dAf,(size_t)M*K*4)); CHECK_CUDA(cudaMalloc(&dBf,(size_t)N*K*4));
  CHECK_CUDA(cudaMalloc(&dRef,(size_t)M*N*4));
  CHECK_CUDA(cudaMalloc(&dAp,(size_t)M*K/2)); CHECK_CUDA(cudaMalloc(&dBp,W.packed.size()));
  CHECK_CUDA(cudaMalloc(&dAsp,(size_t)M*(K/16)*4)); CHECK_CUDA(cudaMalloc(&dBsp,(size_t)N*(K/16)*4));
  CHECK_CUDA(cudaMemcpy(dAp,A.packed.data(),(size_t)M*K/2,cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dBp,W.packed.data(),W.packed.size(),cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dAsp,A.scale_plain.data(),(size_t)M*(K/16)*4,cudaMemcpyHostToDevice));
  std::vector<float> bg(W.scale_plain.size());
  for(size_t i=0;i<bg.size();++i) bg[i]=W.scale_plain[i]*W.gscale;
  CHECK_CUDA(cudaMemcpy(dBsp,bg.data(),bg.size()*4,cudaMemcpyHostToDevice));
  dequant_f32<<<(unsigned)M,256>>>(dAp,dAsp,dAf,K);
  dequant_f32<<<(unsigned)N,256>>>(dBp,dBsp,dBf,K);
  CHECK_CUDA(cudaDeviceSynchronize());
  cublasHandle_t cb; cublasCreate(&cb);
  float al=1.f,be=0.f;
  cublasSgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,(int)N,(int)M,(int)K,&al,dBf,(int)K,dAf,(int)K,&be,dRef,(int)N);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> ref((size_t)M*N);
  CHECK_CUDA(cudaMemcpy(ref.data(),dRef,ref.size()*4,cudaMemcpyDeviceToHost));
  cublasDestroy(cb);
  cudaFree(dAf);cudaFree(dBf);cudaFree(dRef);cudaFree(dAp);cudaFree(dBp);cudaFree(dAsp);cudaFree(dBsp);
  return ref; // row-major (M,N)
}

struct Err { double rms, maxe; };
static Err compare(const std::vector<uint16_t>& got,int64_t M,int64_t N,const std::vector<float>& ref){
  double sse=0,maxe=0;
  for(int64_t n=0;n<N;++n) for(int64_t m=0;m<M;++m){
    float gv=__half2float(*(__half*)&got[(size_t)m+(size_t)n*M]);
    double e=fabs((double)gv-ref[(size_t)m*N+n]); sse+=e*e; if(e>maxe)maxe=e;
  }
  return { sqrt(sse/(double)(M*N)), maxe };
}

static std::vector<float> make_acts(int64_t M,int64_t K,unsigned seed){
  std::vector<float> h((size_t)M*K); srand(seed);
  for(size_t i=0;i<h.size();++i) h[i]=((float)rand()/RAND_MAX-0.5f)*2.f;
  return h;
}


// ---------------------------------------------------------------------------
// consensus-voting addition: batched GEMV validation for the NVFP4 vote path.
// Reads M activation rows (f32, row-major M x K) written by gpu_check.py,
// quantizes them with the same per-block-16 NVFP4 quantizer used by dory2_gemm,
// runs the native cuBLASLt FP4 tensor-core GEMM against the checkpoint's
// packed weights, and writes the FP16-decoded output rows as f32.
// ---------------------------------------------------------------------------
int main(int argc, char** argv){
  if(argc<5){ fprintf(stderr,"usage: gpu_nvfp4_validate <weightdir> <xfile.f32> <M> <outfile.f32>\n"); return 2; }
  std::string dir=argv[1], xfile=argv[2], outfile=argv[4];
  int64_t M=atoll(argv[3]);
  int dev=0; cudaDeviceProp prop; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop,dev);
  printf("# device=%s cc=%d.%d SMPs=%d cublasLt=%zu load=%.1f\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount,cublasLtGetVersion(),read_loadavg());
  Weight W=load_weight(dir);
  int64_t N=W.N,K=W.K;
  printf("# weight=%s N=%ld K=%ld global_scale=%.6e M=%ld\n",dir.c_str(),(long)N,(long)K,W.gscale,(long)M);
  // load activations
  std::vector<uint8_t> xraw=read_file(xfile);
  if((int64_t)xraw.size()!=M*K*4){ fprintf(stderr,"xfile size mismatch: got %zu expected %ld\n",xraw.size(),(long)(M*K*4)); return 1; }
  std::vector<float> hA((size_t)M*K);
  memcpy(hA.data(),xraw.data(),xraw.size());
  Operand A=quantize_rows(hA,M,K);
  LtCtx ctx;
  void *dA,*dAs,*dB,*dBs,*dD;
  CHECK_CUDA(cudaMalloc(&dA,A.packed.size())); CHECK_CUDA(cudaMemcpy(dA,A.packed.data(),A.packed.size(),cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&dAs,A.blocked.size())); CHECK_CUDA(cudaMemcpy(dAs,A.blocked.data(),A.blocked.size(),cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&dB,W.packed.size())); CHECK_CUDA(cudaMemcpy(dB,W.packed.data(),W.packed.size(),cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&dBs,W.blocked.size())); CHECK_CUDA(cudaMemcpy(dBs,W.blocked.data(),W.blocked.size(),cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&dD,(size_t)M*N*2));
  Resolved rg;
  if(!resolve(ctx,M,N,K,dA,dB,dD,dAs,dBs,W.gscale,-1,rg)){ printf("RESULT gemv NOALGO\n"); return 1; }
  exec(ctx,rg,dA,dB,dD,W.gscale); CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint16_t> got((size_t)M*N);
  CHECK_CUDA(cudaMemcpy(got.data(),dD,got.size()*2,cudaMemcpyDeviceToHost));
  std::vector<float> out((size_t)M*N);
  // dD layout is CUDA_R_16F (M,N,ld=M) -> column-major: element (m,n) at n*M+m
  for(int64_t n=0;n<N;++n) for(int64_t m=0;m<M;++m) out[(size_t)m*N+n]=__half2float(*(__half*)&got[(size_t)m+(size_t)n*M]);
  FILE* f=fopen(outfile.c_str(),"wb");
  if(!f){ fprintf(stderr,"cannot write %s\n",outfile.c_str()); return 1; }
  fwrite(out.data(),4,out.size(),f); fclose(f);
  printf("RESULT gemv M=%ld N=%ld K=%ld out=%s load=%.1f\n",(long)M,(long)N,(long)K,outfile.c_str(),read_loadavg());
  resolved_destroy(rg);
  cudaFree(dA); cudaFree(dAs); cudaFree(dB); cudaFree(dBs); cudaFree(dD);
  return 0;
}
