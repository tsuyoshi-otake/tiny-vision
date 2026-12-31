// Node-API module, C++17. The JS wrapper pads all spatial input strides to
// 16. Each packed block stores U, V and two scalar gains, in that order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#if __has_include(<node_api.h>)
#include <node_api.h>
#else
// Minimal stable Node-API ABI declarations for runtime-only installations.
extern "C" {
using napi_env = struct napi_env__*;
using napi_value = struct napi_value__*;
using napi_callback_info = struct napi_callback_info__*;
using napi_callback = napi_value(*)(napi_env,napi_callback_info);
using napi_typedarray_type = int;
constexpr int napi_float32_array = 7;
int napi_get_cb_info(napi_env,napi_callback_info,size_t*,napi_value*,napi_value*,void**);
int napi_get_value_uint32(napi_env,napi_value,uint32_t*);
int napi_get_value_bool(napi_env,napi_value,bool*);
int napi_get_typedarray_info(napi_env,napi_value,napi_typedarray_type*,size_t*,void**,napi_value*,size_t*);
int napi_create_function(napi_env,const char*,size_t,napi_callback,void*,napi_value*);
int napi_throw_error(napi_env,const char*,const char*);
}
#endif

namespace {
constexpr int SQUARE=9*256+16, LAST=3*256+16, HEAD=4*SQUARE+LAST;
constexpr int BLOCK=16*32+20*16+2;
constexpr int TOP=60, RECORD=18;

#ifdef __AVX512F__
// Match the polynomial used by person/kernels/network.rs, with FMA.
static inline __m512 silu(__m512 x) {
    auto v=[](float k){return _mm512_set1_ps(k);};
    __m512 z=_mm512_min_ps(v(120),_mm512_max_ps(v(-120),_mm512_mul_ps(x,v(-1.44269504f))));
    __m512 t=_mm512_add_ps(z,v(12582912)), r=_mm512_sub_ps(z,_mm512_sub_ps(t,v(12582912)));
    __m512 e=_mm512_fmadd_ps(v(.009570102f),r,v(.055917863f));
    e=_mm512_fmadd_ps(e,r,v(.24024744f));
    e=_mm512_fmadd_ps(e,r,v(.6931218f));
    e=_mm512_fmadd_ps(e,r,v(.9999993f));
    auto shift=_mm512_slli_epi32(_mm512_castps_si512(t),23);
    auto a=_mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(e),shift));
    return _mm512_div_ps(x,_mm512_add_ps(v(1),a));
}
static inline void expand(__m512 z, const float* block, float* dst) {
    alignas(64) float src[16], hidden[32];
    _mm512_store_ps(src,z);
    __m512 h=_mm512_setzero_ps(), tail=h;
    for(int j=0;j<16;j++) {
        __m512 a=_mm512_set1_ps(src[j]);
        h=_mm512_fmadd_ps(a,_mm512_loadu_ps(block+32*j),h);
        tail=_mm512_fmadd_ps(a,_mm512_loadu_ps(block+32*j+16),tail);
    }
    auto main=silu(_mm512_fmadd_ps(h,_mm512_set1_ps(block[832]),z));
    _mm512_store_ps(hidden,silu(h));
    _mm512_store_ps(hidden+16,silu(tail));
    __m512 residual=_mm512_setzero_ps();
    for(int j=0;j<20;j++)
        residual=_mm512_fmadd_ps(_mm512_set1_ps(hidden[j]),_mm512_loadu_ps(block+512+j*16),residual);
    _mm512_storeu_ps(dst,_mm512_fmadd_ps(silu(residual),_mm512_set1_ps(block[833]),main));
}
template<int K, int N>
inline void pixels(const float* src, float* dst, int stride, const float* weights, const float* block) {
    __m512 z[N];
    for(int i=0;i<N;i++)z[i]=_mm512_loadu_ps(weights+3*K*256);
    for(int y=0;y<3;y++){
        const float* input=src+y*stride;
        for(int t=0;t<K*16;t++){
            auto a=_mm512_loadu_ps(weights+(y*K*16+t)*16);
            for(int j=0;j<N;j++)z[j]=_mm512_fmadd_ps(a,_mm512_set1_ps(input[t+16*j]),z[j]);
        }
    }
    for(int j=0;j<N;j++)expand(z[j],block,dst+16*j);
}
#else
inline float silu(float x) {return x/(1+std::exp(-x));}
template<int K, int N>
inline void pixels(const float* src, float* dst, int stride, const float* weights, const float* block) {
    for(int n=0;n<N;n++) {
        float z[16],h[20]={},g[16]={};
        std::copy_n(weights+3*K*256,16,z);
        for(int y=0;y<3;y++)for(int t=0;t<K*16;t++)
            for(int j=0;j<16;j++)z[j]+=src[16*n+y*stride+t]*weights[(y*K*16+t)*16+j];
        for(int i=0;i<16;i++)for(int j=0;j<20;j++)h[j]+=z[i]*block[32*i+j];
        for(int i=0;i<20;i++){
            float a=silu(h[i]);
            for(int j=0;j<16;j++)g[j]+=a*block[512+i*16+j];
        }
        for(int j=0;j<16;j++)dst[n*16+j]=silu(z[j]+block[832]*h[j])+block[833]*silu(g[j]);
    }
}
#endif

template<int K=3>
void conv(const float* x,float* y,int w,int h,int layer,const float* net,const float* blocks) {
    const int d=layer<3?1:2, u=w+1-K;
    const float *kernel=net+SQUARE*layer, *block=blocks+BLOCK*layer;
    for(int j=0;j<h-2*d;j++){
        int i=0;
        for(;i+8<=u;i+=8)pixels<K,8>(x+16*i,y+16*i,16*w*d,kernel,block);
        for(;i<u;i++)pixels<K,1>(x+16*i,y+16*i,16*w*d,kernel,block);
        x+=16*w;y+=16*u;
    }
}

void top(const float* x,int n,const float* net,float* out) {
    const float* head=net+HEAD;
    int ids[TOP],count=0;
    float scores[TOP];
    for(int i=0;i<n;i++) {
        float s=head[80];
        for(int j=0;j<16;j++)s+=x[i*16+j]*head[j];
        if(count==TOP&&s<=scores[TOP-1])continue;
        int k=std::min(count,TOP-1);
        while(k&&s>scores[k-1]){scores[k]=scores[k-1];ids[k]=ids[k-1];k--;}
        scores[k]=s;ids[k]=i;
        count=std::min(count+1,TOP);
    }
    for(int k=0;k<count;k++,out+=RECORD){
        const float* a=x+16*ids[k];
        out[0]=scores[k];out[5]=float(ids[k]);
        for(int i=1;i<5;i++) {
            float s=head[80+i];
            for(int j=0;j<16;j++)s+=a[j]*head[i*16+j];
            out[i]=s;
        }
        for(int i=0;i<8;i++)out[i+6]=(a[i]+a[i+8])*.5f;
        for(int i=0;i<4;i++)out[i+14]=std::abs(a[i]-a[i+8])*.5f;
    }
}
void compute(const float* input, int w, int h, const float* blocks, const float* first,
             const float* second, const float* third, float* work, float* out, bool direct){
    const int n=w*h*16, cells=(w-8)*(h-14);
    // The first convolution writes to b. Input may overlap a, which is
    // only overwritten when no longer needed by any later branch.
    float *a=work,*b=a+n,*c=b+n,*d=c+n;
    conv(input,b,w,h,0,first,blocks);
    conv(b,c,w-2,h-2,1,first,blocks);
    conv(c,d,w-4,h-4,2,first,blocks);
    auto finish=[&](const float* net,int slot) {
        conv(d,a,w-6,h-6,3,net,blocks);
        conv<1>(a,b,w-8,h-10,4,net,blocks);
        if(direct)std::copy_n(b,cells*16,out);
        else top(b,cells,net,out+slot*TOP*RECORD);
    };
    finish(first,0);
    if(third)finish(third,2);
    if(second){
        conv(c,d,w-4,h-4,2,second,blocks);
        finish(second,1);
    }
}
napi_value run(napi_env env,napi_callback_info info) {
    size_t n=10;
    napi_value v[10];
    uint32_t w,h;
    bool direct;
    auto error=[&]()->napi_value{
        napi_throw_error(env,nullptr,"Invalid full30 input, grid dimensions or workspace");
        return nullptr;
    };
    if(napi_get_cb_info(env,info,&n,v,nullptr,nullptr)||n!=10||
       napi_get_value_uint32(env,v[1],&w)||napi_get_value_uint32(env,v[2],&h)||
       napi_get_value_bool(env,v[9],&direct)||w<9||h<15||uint64_t(w)*h>16000000)return error();
    float* ptr[10]={};
    auto check=[&](int i,size_t expected,bool optional=false){
        size_t length;
        napi_typedarray_type type;
        void* raw;
        if(napi_get_typedarray_info(env,v[i],&type,&length,&raw,nullptr,nullptr)||type!=napi_float32_array)return false;
        if(!length&&optional)return true;
        if(!raw||length!=expected)return false;
        ptr[i]=static_cast<float*>(raw);
        return true;
    };
    if(!check(0,w*h*16)||!check(3,5*BLOCK)||!check(4,HEAD+85)||
       !check(5,HEAD+85,true)||!check(6,HEAD+85,true)||!check(7,w*h*64)||
       !check(8,direct?(w-8)*(h-14)*16:3*TOP*RECORD))return error();
    compute(ptr[0],w,h,ptr[3],ptr[4],ptr[5],ptr[6],ptr[7],ptr[8],direct);
    return v[8];
}
}
extern "C" napi_value napi_register_module_v1(napi_env env,napi_value) {
    napi_value fn;
    return napi_create_function(env,"run",3,run,nullptr,&fn)?nullptr:fn;
}
