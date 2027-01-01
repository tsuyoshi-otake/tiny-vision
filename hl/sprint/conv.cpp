// CPU implementation of person/kernels/{lib,network}.rs for the existing
// WASM memory layout. Each vector contains one cell's 16 output channels.
// No FMA or reassociation. The same source builds for AVX2 and AVX-512.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
namespace {
constexpr int biasIndex=38400, headIndex=biasIndex+80, layerSize=9216;
// On AVX2, use explicit pairs of eight. GCC lowering a 64-byte vector
// on a 32-byte SIMD target can spill every intermediate via the stack.
#ifdef __AVX512F__
using Lane = float __attribute__((vector_size(64),aligned(4),may_alias));
using Bits = uint32_t __attribute__((vector_size(64),aligned(4),may_alias));
using V=Lane;
#else
using Lane = float __attribute__((vector_size(32),aligned(4),may_alias));
using Bits = uint32_t __attribute__((vector_size(32),aligned(4),may_alias));
struct V {
 Lane lo,hi;
 inline V operator+(const V& y)const{return {lo+y.lo,hi+y.hi};}
 inline V operator-(const V& y)const{return {lo-y.lo,hi-y.hi};}
 inline V operator*(float x)const{return {lo*x,hi*x};}
 inline V& operator+=(const V& y){lo+=y.lo;hi+=y.hi;return *this;}
};
#endif
static_assert(sizeof(V)==64);
inline Lane activate(Lane x){
 Lane z=x*(-1.4426950408889634f);
 z=z>120.f?120.f:z;
 z=z< -120.f?-120.f:z;
 const Lane t=z+12582912.f,r=z-(t-12582912.f);
 Lane e=0.009570102f*r+0.055917863f;
 e=e*r+0.24024744f;
 e=e*r+0.6931218f;
 e=e*r+0.9999993f;
 return x/(1.f+std::bit_cast<Lane>(std::bit_cast<Bits>(e)+(std::bit_cast<Bits>(t)<<23)));
}
inline V silu(const V& x){
#ifdef __AVX512F__
 return activate(x);
#else
 return {activate(x.lo),activate(x.hi)};
#endif
}
inline void forward(V v0,V v1,V v2,V v3,V v4,V v5,V* dst,int stride){
 const V a=v4-v2*4.f,b=v3-v1*4.f,c=v4-v2,e=(v3-v1)*2.f;
 dst[0]=v0*4.f-v2*5.f+v4;
 dst[stride]=a+b; dst[2*stride]=a-b;
 dst[3*stride]=c+e; dst[4*stride]=c-e;
 dst[5*stride]=v1*4.f-v3*5.f+v5;
}
inline void inverse(const V* src,int stride,V* dst){
 const V a=src[stride]+src[2*stride],b=src[stride]-src[2*stride];
 const V c=src[3*stride]+src[4*stride],d=(src[3*stride]-src[4*stride])*2.f;
 dst[0]=src[0]+a+c;dst[1]=b+d;dst[2]=a+c*4.f;dst[3]=b+d*4.f+src[5*stride];
}
template<int batch> inline void productBlock(const float* x,V* y,const V* m,int channels){
 V s[batch]={};
 for(int k=0;k<channels;k++){
  const V weight=m[k];
  #pragma GCC unroll 16
  for(int i=0;i<batch;i++)s[i]+=weight*x[16*i+k];
 }
 for(int i=0;i<batch;i++)y[i]=s[i];
}
__attribute__((noinline))
void products(const V* src,V* y,int n,const float* weight,int channels){
 const V* m=reinterpret_cast<const V*>(weight);
 const float* x=reinterpret_cast<const float*>(src);
 int i=0;
#ifdef __AVX512F__
 for(;i+8<=n;i+=8)productBlock<8>(x+16*i,y+i,m,channels);
#endif
 for(;i+4<=n;i+=4)productBlock<4>(x+16*i,y+i,m,channels);
 if(i+2<=n){productBlock<2>(x+16*i,y+i,m,channels);i+=2;}
 if(i<n)productBlock<1>(x+16*i,y+i,m,channels);
}
__attribute__((noinline,noclone))
void convolve(const float* net,int layer,const V* src,V* dst,int w,int h,V* temp){
 const int d=layer<3?1:2,u=layer==4?w:w-2,v=h-2*d,stride=w+8;
 const V bias=reinterpret_cast<const V*>(net+biasIndex)[layer];
 const float* mat=net+layerSize*layer;
 V* rows=temp;
 V* wide=rows+6*stride;
 V* prod=wide+6*stride;
 V* out=prod+6*stride;
 V* zero=out+6*stride;
 std::memset(zero,0,w*sizeof(V));
 const int tiles=(u+3)/4;
 for(int a=0;a<6;a++)std::memset(rows+a*stride+w,0,8*sizeof(V));
 for(int top=0;top<v;top+=4*d)for(int phase=0;phase<d;phase++){
  const int y=top+phase;
  if(y>=v)break;
  const int count=std::min(4,(v-y+d-1)/d);
  const V* line[6];
  for(int i=0;i<6;i++)line[i]=y+i*d<h?src+(y+i*d)*w:zero;
  for(int i=0;i<w;i++)forward(line[0][i],line[1][i],line[2][i],line[3][i],line[4][i],line[5][i],rows+i,stride);
  if(count<4)std::memset(wide+5*stride,0,u*sizeof(V));
  for(int a=0;a<(count==4?6:5);a++){
   V* r=rows+a*stride;
   V* o=wide+a*stride;
   if(layer==4){products(r,o,u,mat+256*a,16);continue;}
   for(int t=0;t<tiles;t++){
    const V* q=r+4*t;
    forward(q[0],q[1],q[2],q[3],q[4],q[5],prod+t,tiles);
   }
   if(u%4)out[6*tiles-1]=V{};
   for(int b=0;b<6;b++)products(prod+b*tiles,out+b*tiles,tiles-(b==5&&u%4!=0),
      mat+256*(6*a+b),layer==0?15:16);
   for(int t=0;t<tiles;t++)inverse(out+t,tiles,o+4*t);
  }
  for(int i=0;i<u;i++){
   V z[4];
   inverse(wide+i,stride,z);
   for(int k=0;k<count;k++)dst[(y+k*d)*u+i]=silu(z[k]+bias);
  }
 }
}
int strongest(const float* net,const V* src,int n,float* out){
 const float* head=net+headIndex;
 const float* bias=head+80;
 using Four=float __attribute__((vector_size(16),aligned(4),may_alias));
 const auto weights=reinterpret_cast<const Four*>(head);
 float best[60];int indices[60],count=0;
 for(int i=0;i<n;i++){
  const auto row=reinterpret_cast<const Four*>(src+i);
  const Four s=(row[0]*weights[0]+row[1]*weights[1])+(row[2]*weights[2]+row[3]*weights[3]);
  const float score=(s[0]+s[2])+(s[1]+s[3])+bias[0];
  if(count==60&&score<=best[59])continue;
  int j=std::min(count,59);
  for(;j>0&&score>best[j-1];--j){best[j]=best[j-1];indices[j]=indices[j-1];}
  best[j]=score;indices[j]=i;
  if(count<60)++count;
 }
 for(int i=0;i<count;i++){
  const float* q=reinterpret_cast<const float*>(src+indices[i]);
  float* o=out+18*i;
  o[0]=best[i];o[5]=float(indices[i]);
  for(int j=1;j<=4;j++){
   float s=bias[j];
   for(int t=0;t<16;t++)s+=q[t]*head[16*j+t];
   o[j]=s;
  }
  for(int j=0;j<8;j++){
   o[6+j]=(q[j]+q[j+8])*.5f;
   if(j<4)o[14+j]=std::fabs(q[j]-q[j+8])*.5f;
  }
 }
 return count;
}
} // namespace
extern "C" unsigned KERNEL(int w,int h,const float* aNet,const float* bNet,const float* detail,float* work,float* out){
 const int n=w*h+1;
 V* a=reinterpret_cast<V*>(work);
 V *b=a+n,*c=b+n,*d=c+n,*tmp=d+n;
 convolve(aNet,0,a,b,w,h,tmp);
 convolve(aNet,1,b,c,w-2,h-2,tmp);
 convolve(aNet,2,c,d,w-4,h-4,tmp);
 auto finish=[&](const float* net,int offset){
  convolve(net,3,d,a,w-6,h-6,tmp);
  convolve(net,4,a,b,w-8,h-10,tmp);
  return unsigned(strongest(net,b,(w-8)*(h-14),out+offset*60*18));
 };
 unsigned flags=finish(aNet,0);
 if(detail)flags|=finish(detail,2)<<16;
 if(bNet){convolve(bNet,2,c,d,w-4,h-4,tmp);flags|=finish(bNet,1)<<8;}
 return flags;
}
