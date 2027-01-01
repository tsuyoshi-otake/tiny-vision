// Small Node-API adapter. Only ordinary ArrayBuffer instances; synchronous
// use, no retained pointers or shared module state between worker threads.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#if __has_include(<node_api.h>)
#include <node_api.h>
#else
// Stable subset of Node-API for Linux installations without the dev headers.
using napi_env=struct napi_env__*;
using napi_value=struct napi_value__*;
using napi_callback_info=struct napi_callback_info__*;
using napi_callback=napi_value(*)(napi_env,napi_callback_info);
extern "C" {
 int napi_get_cb_info(napi_env,napi_callback_info,size_t*,napi_value*,napi_value*,void**);
 int napi_get_value_uint32(napi_env,napi_value,uint32_t*);
 int napi_get_arraybuffer_info(napi_env,napi_value,void**,size_t*);
 int napi_create_uint32(napi_env,uint32_t,napi_value*);
 int napi_create_function(napi_env,const char*,size_t,napi_callback,void*,napi_value*);
 int napi_throw_range_error(napi_env,const char*,const char*);
}
#endif
using Run=unsigned(int,int,const float*,const float*,const float*,float*,float*);
extern "C" Run scan512,scan256;
namespace {
napi_value invalid(napi_env env){
 napi_throw_range_error(env,nullptr,"Invalid tiny-vision activation buffer or grid");
 return nullptr;
}
template<Run* kernel>
napi_value call(napi_env env,napi_callback_info info){
 napi_value args[8],ret;
 size_t count=8,bytes=0;
 void* mem=nullptr;
 if(napi_get_cb_info(env,info,&count,args,nullptr,nullptr)||count!=8||
    napi_get_arraybuffer_info(env,args[0],&mem,&bytes)||!mem)return invalid(env);
 uint32_t v[7];
 for(int i=0;i<7;i++)if(napi_get_value_uint32(env,args[i+1],&v[i]))return invalid(env);
 const auto [w,h,a,b,c,work,out]=v;
 if(w<9||h<15||w>16384||h>16384||!a||uint64_t(w)*h>16000000)return invalid(env);
 auto fits=[&](uint32_t off,size_t floats){return off%4==0&&uint64_t(off)+4*floats<=bytes;};
 if(!fits(a,38568)||(b&&!fits(b,38568))||(c&&!fits(c,38568))||
    !fits(work,64ULL*w*h+64+26*16*(w+8))||!fits(out,3*60*18))return invalid(env);
 auto at=[&](uint32_t off){return reinterpret_cast<float*>(static_cast<unsigned char*>(mem)+off);};
 const auto n=kernel(w,h,at(a),b?at(b):nullptr,c?at(c):nullptr,at(work),at(out));
 if(napi_create_uint32(env,n,&ret))return nullptr;
 return ret;
}
}
extern "C" __attribute__((visibility("default")))
napi_value napi_register_module_v1(napi_env env,napi_value exports){
 __builtin_cpu_init();
 if(!__builtin_cpu_supports("avx2"))return exports;
 const char* limit=std::getenv("TINY_VISION_AVX2_ONLY");
 const bool wide=__builtin_cpu_supports("avx512f")&&(!limit||std::strcmp(limit,"1"));
 napi_value fn;
 if(napi_create_function(env,wide?"scan512":"scan256",7,wide?call<scan512>:call<scan256>,nullptr,&fn))return nullptr;
 return fn;
}
