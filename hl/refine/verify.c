// AVX2 / FMA / F16C verifier. Layout is NHWC. Weights are folded FP16 on
// disk and expanded to floats once. Batch norm is folded before conversion.
#include "descriptor.h"
enum { PARAMS=16*9*24+24+24*9*24+24+24*9*32+32+32*9*48+48+48*9*48+48+576*6+6, CAP=24 };
static float parameters[PARAMS+8] __attribute__((aligned(32)));
static float buf0[AREA*24] __attribute__((aligned(32)));
static float buf1[AREA*24] __attribute__((aligned(32)));
void init(const unsigned short *p){
 int i=0;
 for(;i+8<=PARAMS;i+=8)
  _mm256_store_ps(parameters+i,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p+i))));
 for(;i<PARAMS;i++)parameters[i]=_cvtsh_ss(p[i]);
}
static inline __attribute__((always_inline)) const float *conv(const float *p, const float *src,float *dst,
                                                     int w,int h,int c,int k,int stride){
 const float *weight=p+k;
 for(int y=0;y<h;y+=stride)for(int x=0;x<w;x+=stride){
  __m256 a[6];
  for(int j=0;j<k/8;j++)a[j]=_mm256_load_ps(p+8*j);
  for(int yy=0;yy<3;yy++)if((unsigned)(y+yy-1)<(unsigned)h){
   int l=x==0, r=x+1==w?2:3;
   const float *s=src+((y+yy-1)*w+x+l-1)*c;
   const float *q=weight+(yy*3+l)*c*k;
   for(int i=0;i<(r-l)*c;i++,q+=k){
    __m256 f=_mm256_set1_ps(s[i]);
    for(int j=0;j<k/8;j++)a[j]=_mm256_fmadd_ps(f,_mm256_load_ps(q+8*j),a[j]);
   }
  }
  for(int j=0;j<k/8;j++)_mm256_store_ps(dst+8*j,_mm256_max_ps(a[j],_mm256_setzero_ps()));
  dst+=k;
 }
 return weight+c*k*9;
}
void forward(const float *src,float *out){
 const float *p=conv(parameters,src,buf1,10,16,16,24,1);
 p=conv(p,buf1,buf0,10,16,24,24,2);
 p=conv(p,buf0,buf1,5,8,24,32,1);
 p=conv(p,buf1,buf0,5,8,32,48,2);
 p=conv(p,buf0,buf1,3,4,48,48,1);
 for(int j=0;j<6;j++){
  __m256 sum=_mm256_setzero_ps();
  for(int i=0;i<576;i+=8)
   sum=_mm256_fmadd_ps(_mm256_load_ps(buf1+i),_mm256_load_ps(p+j*576+i),sum);
  float a[8];
  _mm256_storeu_ps(a,sum);
  float z=p[3456+j];
  for(int i=0;i<8;i++)z+=a[i];
  out[j]=z;
 }
}
#ifndef TESTLIB
__asm__(".pushsection .rodata\n.balign 32\n"
        "packed:\n.incbin \"cnn.f16\"\n.popsection");
extern const unsigned short packed[];
static unsigned char frame[640*640*4];
static float boxes[CAP*4],results[CAP*6];
static __attribute__((noreturn)) void stop(int status){
 __asm__ volatile("syscall"::"a"(60),"D"(status):"rcx","r11","memory");
 __builtin_unreachable();
}
static void transfer(int fd,void *p,int size,int header){
 while(size){
  long n;
  __asm__ volatile("syscall":"=a"(n):"a"(fd),"D"(fd),"S"(p),"d"(size):"rcx","r11","memory");
  if(n<=0)stop(n||!header||size!=12);
  size-=n;p=(unsigned char*)p+n;
 }
}
__attribute__((noreturn,force_align_arg_pointer)) void _start(void){
 init(packed);
 for(;;){
  unsigned req[3];
  transfer(0,req,12,1);
  unsigned w=req[0],h=req[1],n=req[2];
  if(w-1>=640||h-1>=640||n-1>=CAP)stop(2);
  transfer(0,boxes,16*n,0);
  transfer(0,frame,4*w*h,0);
  for(unsigned j=0;j<n;j++){
   for(int a=0;a<4;a++){
    union {float f;unsigned u;} val={.f=boxes[4*j+a]};
    if(val.u>0x44200000u)stop(2);
   }
   describe(frame,w,h,boxes+4*j,buf0);
   forward(buf0,results+j*6);
  }
  transfer(1,results,24*n,0);
 }
}
#endif
