// thermal_gemm.cu — thermal-determinism harness for native NVFP4 cuBLASLt GEMM on Thor (sm_110a).
// Reuses the validated conventions of ../nvfp4-gemm-dory2/dory2_gemm.cu (TN layout, blocked scale map,
// 128x4 tiles, D=FP16 compute 32F, alpha=global_scale). Fixed activations (srand 1234, M rows) and fixed
// weight => identical inputs on every invocation.
// Build: nvcc -O3 -arch=sm_110a -std=c++17 -o thermal_gemm thermal_gemm.cu -lcublasLt -lcublas
// Subcommands:
//   thermal_gemm dump   <weightdir> <M> <out.bin>
//   thermal_gemm sample <weightdir> <M> <reps> <baseline.bin>
//   thermal_gemm burn   <ms> <ceiling_mC>
// Output bits are compared raw (uint16 bit patterns), not as floats.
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
#include <stdint.h>
#include <unistd.h>
#include <glob.h>

#define CHECK_CUDA(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e_),__FILE__,__LINE__);exit(1);} } while(0)
#define CHECK_LT(x) do { cublasStatus_t s_=(x); if(s_!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cublasLt %s -> %d at %d\n",#x,(int)s_,__LINE__);exit(1);} } while(0)

// ---------------- SHA-256 (self-contained) ----------------
struct Sha256 {
  uint32_t h[8]; uint64_t len=0; uint8_t buf[64]; size_t n=0;
  Sha256(){ static const uint32_t iv[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}; memcpy(h,iv,32); }
  static inline uint32_t rotr(uint32_t x,int n){ return (x>>n)|(x<<(32-n)); }
  void block(const uint8_t* p){
    static const uint32_t K[64]={
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t w[64];
    for(int i=0;i<16;++i) w[i]=((uint32_t)p[4*i]<<24)|((uint32_t)p[4*i+1]<<16)|((uint32_t)p[4*i+2]<<8)|p[4*i+3];
    for(int i=16;i<64;++i){ uint32_t s0=rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3); uint32_t s1=rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10); w[i]=w[i-16]+s0+w[i-7]+s1; }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for(int i=0;i<64;++i){
      uint32_t S1=rotr(e,6)^rotr(e,11)^rotr(e,25); uint32_t ch=(e&f)^((~e)&g); uint32_t t1=hh+S1+ch+K[i]+w[i];
      uint32_t S0=rotr(a,2)^rotr(a,13)^rotr(a,22); uint32_t maj=(a&b)^(a&c)^(b&c); uint32_t t2=S0+maj;
      hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
  }
  void update(const uint8_t* p,size_t l){ len+=l; while(l){ size_t k=std::min((size_t)(64-n),l); memcpy(buf+n,p,k); n+=k; p+=k; l-=k; if(n==64){ block(buf); n=0; } } }
  std::string hex(){ uint64_t bits=len*8; uint8_t pad=0x80; update(&pad,1); uint8_t z=0; while(n!=56) update(&z,1); uint8_t lb[8]; for(int i=0;i<8;++i) lb[i]=(uint8_t)(bits>>(56-8*i)); len-=8; update(lb,8);
    char out[65]; for(int i=0;i<8;++i) sprintf(out+8*i,"%08x",h[i]); out[64]=0; return std::string(out); }
};
static std::string sha256_bytes(const void* p,size_t n){ Sha256 s; s.update((const uint8_t*)p,n); return s.hex(); }

// ---------------- sensors ----------------
static double read_loadavg(){ FILE* f=fopen("/proc/loadavg","r"); if(!f)return -1; double l=-1; if(fscanf(f,"%lf",&l)!=1)l=-1; fclose(f); return l; }
static long read_long_file(const char* p){ FILE* f=fopen(p,"r"); if(!f)return -1; long v=-1; if(fscanf(f,"%ld",&v)!=1)v=-1; fclose(f); return v; }
static long zone_temp(const char* want){
  glob_t g; if(glob("/sys/class/thermal/thermal_zone*",0,nullptr,&g)!=0) return -1;
  long t=-1;
  for(size_t i=0;i<g.gl_pathc && t<0;++i){
    std::string tp=std::string(g.gl_pathv[i])+"/type"; FILE* f=fopen(tp.c_str(),"r"); if(!f) continue;
    char b[64]={0}; if(fgets(b,sizeof(b),f)){ b[strcspn(b,"\n")]=0; if(strcmp(b,want)==0){ std::string tpp=std::string(g.gl_pathv[i])+"/temp"; t=read_long_file(tpp.c_str()); } }
    fclose(f);
  }
  globfree(&g); return t;
}
static double now_ms(){ return std::chrono::duration<double,std::milli>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// ---------------- fp4 codec + weight loader (from dory2_gemm.cu) ----------------
static const float kE2M1[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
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
struct LtCtx { cublasLtHandle_t lt; void* ws=nullptr; size_t ws_size=256ull<<20;
  LtCtx(){ CHECK_LT(cublasLtCreate(&lt)); CHECK_CUDA(cudaMalloc(&ws,ws_size)); }
  ~LtCtx(){ cublasLtDestroy(lt); cudaFree(ws); } };
struct Resolved { cublasLtMatmulDesc_t op=nullptr; cublasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr; cublasLtMatmulAlgo_t algo{}; bool ok=false; };
static void resolved_destroy(Resolved& rg){ if(rg.op)cublasLtMatmulDescDestroy(rg.op); if(rg.la)cublasLtMatrixLayoutDestroy(rg.la); if(rg.lb)cublasLtMatrixLayoutDestroy(rg.lb); if(rg.lc)cublasLtMatrixLayoutDestroy(rg.lc); rg=Resolved{}; }
static bool resolve(LtCtx& ctx,int64_t M,int64_t N,int64_t K,const void* dA,const void* dB,void* dD,
                    const void* sa,const void* sb,float alpha,Resolved& rg){
  CHECK_LT(cublasLtMatmulDescCreate(&rg.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tA=CUBLAS_OP_T,tN=CUBLAS_OP_N;
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_TRANSA,&tA,sizeof(tA)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_TRANSB,&tN,sizeof(tN)));
  int32_t sm=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&sm,sizeof(sm)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sa,sizeof(sa)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(rg.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sb,sizeof(sb)));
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
static std::vector<float> make_acts(int64_t M,int64_t K,unsigned seed){
  std::vector<float> h((size_t)M*K); srand(seed);
  for(size_t i=0;i<h.size();++i) h[i]=((float)rand()/RAND_MAX-0.5f)*2.f;
  return h;
}

// ---------------- GPU burn kernel ----------------
__global__ void burn_kernel(float* sink, unsigned long long cycles){
  unsigned long long start=clock64();
  float a=1.0001f+threadIdx.x*1e-6f, b=0.99999f, c=0.5000001f;
  float x=threadIdx.x*1e-4f, y=blockIdx.x*1e-4f, z=1.0000001f;
  for(;;){
    #pragma unroll 8
    for(int i=0;i<512;++i){ a=fmaf(a,b,c); x=fmaf(x,z,y); y=fmaf(y,b,a); z=fmaf(z,x,c); }
    if(clock64()-start>=cycles) break;
  }
  sink[(size_t)blockIdx.x*blockDim.x+threadIdx.x]=a+x+y+z;
}

struct GemmEnv {
  int64_t M,N,K; Weight W; bool initialized=false; LtCtx* ctx=nullptr; Resolved rg; Operand A;
  void *dA=nullptr,*dAs=nullptr,*dB=nullptr,*dBs=nullptr,*dD=nullptr; std::vector<uint16_t> host;
  void init(const std::string& dir,int64_t m){
    if(initialized) return;
    M=m; W=load_weight(dir); N=W.N; K=W.K;
    ctx=new LtCtx();
    std::vector<float> hA=make_acts(M,K,1234);
    A=quantize_rows(hA,M,K);
    CHECK_CUDA(cudaMalloc(&dA,A.packed.size())); CHECK_CUDA(cudaMemcpy(dA,A.packed.data(),A.packed.size(),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dAs,A.blocked.size())); CHECK_CUDA(cudaMemcpy(dAs,A.blocked.data(),A.blocked.size(),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dB,W.packed.size())); CHECK_CUDA(cudaMemcpy(dB,W.packed.data(),W.packed.size(),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dBs,W.blocked.size())); CHECK_CUDA(cudaMemcpy(dBs,W.blocked.data(),W.blocked.size(),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dD,(size_t)M*N*2));
    if(!resolve(*ctx,M,N,K,dA,dB,dD,dAs,dBs,W.gscale,rg)){ fprintf(stderr,"resolve NOALGO\n"); exit(1); }
    host.resize((size_t)M*N);
    initialized=true;
  }
  double run_once_hash(std::string& hash){ // returns wall us
    auto t0=std::chrono::steady_clock::now();
    exec(*ctx,rg,dA,dB,dD,W.gscale);
    CHECK_CUDA(cudaStreamSynchronize(0));
    auto t1=std::chrono::steady_clock::now();
    CHECK_CUDA(cudaMemcpy(host.data(),dD,host.size()*2,cudaMemcpyDeviceToHost));
    hash=sha256_bytes(host.data(),host.size()*2);
    return std::chrono::duration<double,std::micro>(t1-t0).count();
  }
};

int main(int argc,char** argv){
  if(argc<2){ fprintf(stderr,"usage: thermal_gemm <dump|sample|burn> ...\n"); return 2; }
  std::string cmd=argv[1];
  if(cmd=="burn"){
    double ms=argc>2?atof(argv[2]):1000.0;
    long ceiling=argc>3?atol(argv[3]):70000;
    float* sink; CHECK_CUDA(cudaMalloc(&sink,80*256*4));
    int dev=0; cudaDeviceProp prop; cudaGetDeviceProperties(&prop,dev);
    int grid=prop.multiProcessorCount*4;
    double t0=now_ms(), slice=100.0; long maxz=-1; int aborted=0; double hot_ms=0; double next_log=t0+1000.0;
    while(now_ms()-t0<ms){
      // safety check every slice: abort if ANY zone >= ceiling_passed or >= hard 90000
      long z=zone_temp("tj-thermal"); if(z>maxz)maxz=z;
      long zg=zone_temp("gpu-thermal"); long zc=zone_temp("cpu-thermal"); long zs=zone_temp("soc012-thermal"); long zs2=zone_temp("soc345-thermal");
      long zmax=std::max(std::max(std::max(z,zg),std::max(zc,zs)),zs2);
      if(zmax>=ceiling||zmax>=90000){ aborted=1; break; }
      unsigned long long cyc=(unsigned long long)(slice*1.0e-3*1.575e9);
      burn_kernel<<<grid,256>>>(sink,cyc);
      CHECK_CUDA(cudaDeviceSynchronize());
      hot_ms+=slice;
      if(now_ms()>=next_log){ next_log+=1000.0;
        long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
        printf("BURNLOG ms=%.0f tj_mC=%ld max_zone_mC=%ld freq_gpc_khz=%ld vdd_mV=%ld curr_mA=%ld power_W=%.2f\n",now_ms()-t0,z,zmax,read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),mv,ma,(double)mv*(double)ma*1e-6);
        fflush(stdout);
      }
    }
    double elapsed=now_ms()-t0;
    long z=zone_temp("tj-thermal"); if(z>maxz)maxz=z;
    long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
    printf("BURN elapsed_ms=%.0f burn_ms=%.0f aborted=%d max_tj_mC=%ld end_tj_mC=%ld freq_gpc_khz=%ld vdd_mV=%ld curr_mA=%ld power_W=%.2f\n",
      elapsed,hot_ms,aborted,maxz,z,read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),mv,ma,(double)mv*(double)ma*1e-6);
    fflush(stdout);
    cudaFree(sink);
    return 0;
  }
  if(cmd=="burn_tc"){
    // tensor-core burn: FP16 cublasGemmEx loop on 4096^3; same safety ceiling semantics as burn.
    double ms=argc>2?atof(argv[2]):1000.0; long ceiling=argc>3?atol(argv[3]):70000;
    int n=4096; size_t bytes=(size_t)n*n*2;
    void *A,*B,*C; CHECK_CUDA(cudaMalloc(&A,bytes)); CHECK_CUDA(cudaMalloc(&B,bytes)); CHECK_CUDA(cudaMalloc(&C,bytes));
    CHECK_CUDA(cudaMemset(A,0x3c,bytes)); CHECK_CUDA(cudaMemset(B,0x3c,bytes));
    cublasHandle_t h; cublasCreate(&h);
    float al=1.f,be=0.f; double t0=now_ms(), next_log=t0+1000.0; long maxz=-1; int aborted=0, iters=0; double hot_ms=0;
    while(now_ms()-t0<ms){
      long z=zone_temp("tj-thermal"); if(z>maxz)maxz=z;
      long zmax=std::max(std::max(std::max(z,zone_temp("gpu-thermal")),std::max(zone_temp("cpu-thermal"),zone_temp("soc012-thermal"))),zone_temp("soc345-thermal"));
      if(zmax>=ceiling||zmax>=90000){ aborted=1; break; }
      // one 4096^3 FP16 GEMM (~0.5 TFLOP) per check
      cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&al,A,CUDA_R_16F,n,B,CUDA_R_16F,n,&be,C,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      CHECK_CUDA(cudaDeviceSynchronize()); ++iters;
      if(now_ms()>=next_log){ next_log+=1000.0;
        long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
        printf("BURNTC ms=%.0f iters=%d tj_mC=%ld max_zone_mC=%ld freq_gpc_khz=%ld vdd_mV=%ld curr_mA=%ld power_W=%.2f\n",now_ms()-t0,iters,z,zmax,read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),mv,ma,(double)mv*(double)ma*1e-6);
        fflush(stdout);
      }
    }
    long z=zone_temp("tj-thermal"); if(z>maxz)maxz=z;
    long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
    printf("BURNTC elapsed_ms=%.0f iters=%d aborted=%d max_tj_mC=%ld end_tj_mC=%ld freq_gpc_khz=%ld power_W=%.2f\n",now_ms()-t0,iters,aborted,maxz,z,read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),(double)mv*(double)ma*1e-6);
    fflush(stdout);
    cublasDestroy(h); cudaFree(A); cudaFree(B); cudaFree(C);
    return 0;
  }
  std::string dir=argv[2]; int64_t M=argc>3?atoll(argv[3]):512;
  GemmEnv env; env.init(dir,M);
  if(cmd=="burn_nvfp4"){
    // burn using the resolved NVFP4 GEMM itself in a tight loop (heating only; bits irrelevant here)
    double ms=argc>4?atof(argv[4]):1000.0; long ceiling=argc>5?atol(argv[5]):70000;
    double t0=now_ms(), next_log=t0+1000.0; long maxz=-1; int aborted=0; long iters=0;
    while(now_ms()-t0<ms){
      long z=zone_temp("tj-thermal"); if(z>maxz)maxz=z;
      long zmax=std::max(std::max(std::max(z,zone_temp("gpu-thermal")),std::max(zone_temp("cpu-thermal"),zone_temp("soc012-thermal"))),zone_temp("soc345-thermal"));
      if(zmax>=ceiling||zmax>=90000){ aborted=1; break; }
      for(int k=0;k<200;++k){ exec(*env.ctx,env.rg,env.dA,env.dB,env.dD,env.W.gscale); }
      CHECK_CUDA(cudaStreamSynchronize(0)); iters+=200;
      if(now_ms()>=next_log){ next_log+=1000.0;
        long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
        printf("BURNF4 ms=%.0f iters=%ld tj_mC=%ld max_zone_mC=%ld freq_gpc_khz=%ld power_W=%.2f\n",now_ms()-t0,iters,z,zmax,read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),(double)mv*(double)ma*1e-6);
        fflush(stdout);
      }
    }
    long z=zone_temp("tj-thermal"); if(z>maxz)maxz=z;
    long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
    printf("BURNF4 elapsed_ms=%.0f iters=%ld aborted=%d max_tj_mC=%ld end_tj_mC=%ld freq_gpc_khz=%ld power_W=%.2f\n",now_ms()-t0,iters,aborted,maxz,z,read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),(double)mv*(double)ma*1e-6);
    fflush(stdout);
    return 0;
  }
  if(cmd=="dump"){
    std::string out=argv[4]; // dump <weightdir> <M> <out.bin>
    std::string h; double us=env.run_once_hash(h);
    FILE* f=fopen(out.c_str(),"wb"); if(!f){perror("dump");return 1;}
    fwrite(env.host.data(),2,env.host.size(),f); fclose(f);
    printf("DUMP file=%s bytes=%zu sha256=%s gemm_us=%.1f\n",out.c_str(),env.host.size()*2,h.c_str(),us);
    return 0;
  }
  if(cmd=="sample"){
    int reps=argc>4?atoi(argv[4]):8;
    std::string basepath=argc>5?argv[5]:"";
    std::vector<uint16_t> base;
    if(!basepath.empty()){ std::vector<uint8_t> raw=read_file(basepath); base.resize(raw.size()/2); memcpy(base.data(),raw.data(),raw.size()); }
    std::vector<std::string> hashes; std::vector<double> uss;
    for(int r=0;r<reps;++r){ std::string h; double us=env.run_once_hash(h); hashes.push_back(h); uss.push_back(us); }
    // distinct count + compare the LAST run against baseline bytes
    int distinct=1; uint32_t flips=0;
    for(int r=1;r<reps;++r) if(hashes[r]!=hashes[0]){ distinct++; }
    size_t diff_elems=0; double maxdiff=0; long first_diff=-1;
    for(int r=0;r<reps;++r) if(hashes[r]!=hashes[0]){ flips++; }
    if(!base.empty()){
      for(size_t i=0;i<env.host.size();++i){ uint16_t a=env.host[i], b=base[i]; if(a!=b){ ++diff_elems; if(first_diff<0) first_diff=(long)i; double da=fabs((double)__half2float(*(__half*)&a)-(double)__half2float(*(__half*)&b)); if(da>maxdiff)maxdiff=da; } }
    }
    std::sort(uss.begin(),uss.end()); double med=uss[uss.size()/2];
    long mv=read_long_file("/sys/class/hwmon/hwmon6/in1_input"), ma=read_long_file("/sys/class/hwmon/hwmon6/curr1_input");
    long mv2=read_long_file("/sys/class/hwmon/hwmon6/in2_input"), ma2=read_long_file("/sys/class/hwmon/hwmon6/curr2_input");
    long mv3=read_long_file("/sys/class/hwmon/hwmon6/in3_input"), ma3=read_long_file("/sys/class/hwmon/hwmon6/curr3_input");
    double pw=(double)mv*(double)ma*1e-6, pw2=(double)mv2*(double)ma2*1e-6, pw3=(double)mv3*(double)ma3*1e-6;
    printf("ROW ts_ms=%.0f sha256=%s reps=%d distinct_hashes=%d intra_reps_diff=%u gemm_us_med=%.1f diff_elems=%zu maxdiff=%.3e first_diff=%ld total_elems=%zu tj_mC=%ld gpu_mC=%ld cpu_mC=%ld soc012_mC=%ld soc345_mC=%ld freq_gpc_khz=%ld freq_nvd_khz=%ld vdd_mV=%ld curr_mA=%ld power_W=%.2f vddcpu_mV=%ld currcpu_mA=%ld p_cpu_soc_W=%.2f v5v0_mV=%ld i5v0_mA=%ld p_5v0_W=%.2f loadavg=%.2f\n",
      now_ms(),hashes.back().c_str(),reps,distinct,flips,med,diff_elems,maxdiff,first_diff,env.host.size(),
      zone_temp("tj-thermal"),zone_temp("gpu-thermal"),zone_temp("cpu-thermal"),zone_temp("soc012-thermal"),zone_temp("soc345-thermal"),
      read_long_file("/sys/class/devfreq/gpu-gpc-0/cur_freq"),read_long_file("/sys/class/devfreq/gpu-nvd-0/cur_freq"),
      mv,ma,pw,mv2,ma2,pw2,mv3,ma3,pw3,read_loadavg());
    fflush(stdout);
    return 0;
  }
  fprintf(stderr,"unknown cmd %s\n",cmd.c_str()); return 2;
}
