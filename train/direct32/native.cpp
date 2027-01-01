// C++17 Node-API inference. First 16 lanes hold B. A further 16 lanes
// are four independent side convolutions, four output channels each.
// Stage five has a second group of four output channels for each side.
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
constexpr int TOP=60, RECORD=18, DENSE=13;
constexpr int HEAD=39*256+5*16+42*320+6*16;
constexpr int GROUP=20*16;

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
// Within a 128-bit quarter, broadcast channel T of that side exclusively.
// The following multiply-add never crosses the boundary of a side.
template<int T, bool Last>
inline void mix(__m512 x,const float* side,const float* tail,__m512& y,__m512& z){
    const __m512 a=_mm512_shuffle_ps(x,x,_MM_SHUFFLE(T,T,T,T));
    y=_mm512_fmadd_ps(_mm512_loadu_ps(side+16*T),a,y);
    if constexpr(Last)z=_mm512_fmadd_ps(_mm512_loadu_ps(tail+16*T),a,z);
}

template<bool First,bool Last,int N>
inline void pixels(const float* in, float* out, int stride, const float* base){
    constexpr int P=Last?3:9, K=P/3, I=First?16:32, O=Last?48:32;
    const float* side=base+P*256+16;
    const float* tail=side+P*GROUP+16;
    __m512 b[N],s[N],t[N];
    for(int i=0;i<N;i++){
        b[i]=_mm512_loadu_ps(base+P*256);
        s[i]=_mm512_loadu_ps(side+P*GROUP);
        t[i]=Last?_mm512_loadu_ps(tail+P*GROUP):_mm512_setzero_ps();
    }
    for(int r=0;r<P;r++){
        const float* src=in+(r/K)*stride+(r%K)*I;
        const float* bs=base+r*256;
        const float* ss=side+r*GROUP;
        const float* ts=Last?tail+r*GROUP:ss;
        for(int j=0;j<(First?15:16);j++){
            auto wb=_mm512_loadu_ps(bs+16*j);
            auto ws=_mm512_loadu_ps(ss+16*j);
            auto wt=Last?_mm512_loadu_ps(ts+16*j):_mm512_setzero_ps();
            for(int i=0;i<N;i++){
                auto x=_mm512_set1_ps(src[I*i+j]);
                b[i]=_mm512_fmadd_ps(wb,x,b[i]);
                s[i]=_mm512_fmadd_ps(ws,x,s[i]);
                if constexpr(Last)t[i]=_mm512_fmadd_ps(wt,x,t[i]);
            }
        }
        if constexpr(!First)for(int i=0;i<N;i++){
            auto x=_mm512_loadu_ps(src+I*i+16);
            mix<0,Last>(x,ss+256,ts+256,s[i],t[i]);
            mix<1,Last>(x,ss+256,ts+256,s[i],t[i]);
            mix<2,Last>(x,ss+256,ts+256,s[i],t[i]);
            mix<3,Last>(x,ss+256,ts+256,s[i],t[i]);
        }
    }
    for(int i=0;i<N;i++){
        _mm512_storeu_ps(out+O*i,silu(b[i]));
        _mm512_storeu_ps(out+O*i+16,silu(s[i]));
        if constexpr(Last)_mm512_storeu_ps(out+O*i+32,silu(t[i]));
    }
}
#else
template<bool First,bool Last,int N>
inline void pixels(const float* in, float* out, int stride, const float* base){
    constexpr int P=Last?3:9, K=P/3, I=First?16:32, O=Last?48:32;
    for(int i=0;i<N;i++)for(int j=0;j<O;j++){
        const int lane=j%16, width=j<16?16:20;
        const float* w=j<16?base:base+P*256+16+(j/16-1)*(P*GROUP+16);
        float a=w[P*width*16+lane];
        for(int r=0;r<P;r++){
            const float* src=in+(r/K)*stride+(i+r%K)*I;
            for(int t=0;t<(First?15:width);t++){
                const int f=t<16?t:t+(lane/4)*4;
                a+=w[(r*width+t)*16+lane]*src[f];
            }
        }
        out[O*i+j]=a/(1+std::exp(-a));
    }
}
#endif

template<bool First=false,bool Last=false>
const float* layer(const float* input,float* output,int w,int h,int dilation,const float* weights){
    constexpr int K=Last?1:3, I=First?16:32, O=Last?48:32;
    const int u=w+1-K, stride=w*dilation*I;
    for(int j=0;j<h-2*dilation;j++){
        int i=0;
        for(;i+8<=u;i+=8)pixels<First,Last,8>(input+I*i,output+O*i,stride,weights);
        for(;i<u;i++)pixels<First,Last,1>(input+I*i,output+O*i,stride,weights);
        input+=w*I;output+=u*O;
    }
    return weights+3*K*256+16+(Last?2:1)*(3*K*GROUP+16);
}

// A common reduction order keeps the dense and top-k projections identical.
[[gnu::noinline]] float project(const float* x,const float* base,const float* side,int slot,int j){
    float a=base[80+j],b=side[40+j];
    for(int i=0;i<16;i++)a+=base[j*16+i]*x[i];
    for(int i=0;i<8;i++)b+=side[j*8+i]*x[16+(i/4)*16+slot*4+i%4];
    return a+b;
}
void readout(const float* x,int n,const float* head,int slot,float* dst,bool dense){
    const float* side=head+85+slot*45;
    int ids[TOP],count=0;
    float scores[TOP];
    for(int i=0;i<n;i++){
        const float* a=x+48*i;
        if(dense){
            for(int j=0;j<5;j++)dst[j]=project(a,head,side,slot,j);
            for(int j=0;j<8;j++)dst[5+j]=a[16+(j/4)*16+slot*4+j%4];
            dst+=DENSE;
            continue;
        }
        float z=project(a,head,side,slot,0);
        if(count==TOP&&z<=scores[TOP-1])continue;
        int k=std::min(count,TOP-1);
        while(k&&z>scores[k-1]){scores[k]=scores[k-1];ids[k]=ids[k-1];k--;}
        scores[k]=z;ids[k]=i;count=std::min(count+1,TOP);
    }
    for(int k=0;k<count;k++,dst+=RECORD){
        const float* a=x+48*ids[k];
        dst[0]=scores[k];dst[5]=float(ids[k]);
        for(int j=1;j<5;j++)dst[j]=project(a,head,side,slot,j);
        for(int i=0;i<8;i++)dst[6+i]=(a[i]+a[i+8])*.5f;
        for(int i=0;i<4;i++)dst[14+i]=std::abs(a[i]-a[i+8])*.5f;
    }
}
napi_value run(napi_env env,napi_callback_info info) {
    size_t argc=8;
    napi_value v[8];
    uint32_t w,h,ns;
    bool dense;
    auto error=[&]()->napi_value{
        napi_throw_error(env,nullptr,"Invalid direct32 grid, model or buffers");
        return nullptr;
    };
    if(napi_get_cb_info(env,info,&argc,v,nullptr,nullptr)||argc!=8||
       napi_get_value_uint32(env,v[1],&w)||napi_get_value_uint32(env,v[2],&h)||
       napi_get_value_uint32(env,v[4],&ns)||napi_get_value_bool(env,v[7],&dense)||
       ns<1||ns>4||w<9||h<15||uint64_t(w)*h>16000000)return error();
    float* ptr[8]={};
    auto check=[&](int i,size_t expected,bool allowLarger=false){
        size_t length;
        napi_typedarray_type type;
        void* raw;
        if(napi_get_typedarray_info(env,v[i],&type,&length,&raw,nullptr,nullptr)||type!=napi_float32_array)return false;
        if(!raw||(allowLarger?length<expected:length!=expected))return false;
        ptr[i]=static_cast<float*>(raw);
        return true;
    };
    const int n=w*h,cells=(w-8)*(h-14),size=dense?DENSE*cells:RECORD*std::min(cells,TOP);
    if(!check(0,16*n)||!check(3,HEAD+85+45*ns)||!check(5,80*n,true)||!check(6,size*ns))return error();
    float* a=ptr[5],*b=a+48*n;
    auto p=layer<true>(ptr[0],a,w,h,1,ptr[3]);
    p=layer(a,b,w-2,h-2,1,p);
    p=layer(b,a,w-4,h-4,1,p);
    p=layer(a,b,w-6,h-6,2,p);
    p=layer<false,true>(b,a,w-8,h-10,2,p);
    for(uint32_t i=0;i<ns;i++)readout(a,cells,p,i,ptr[6]+i*size,dense);
    return v[6];
}
}
extern "C" napi_value napi_register_module_v1(napi_env env,napi_value) {
    napi_value fn;
    return napi_create_function(env,"run",3,run,nullptr,&fn)?nullptr:fn;
}
