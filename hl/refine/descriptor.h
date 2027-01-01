// Shared by patch mining, model training and inference. Each 4x4 cell has
// 8 unsigned gradient bins, colour, contrast, signed edges and two context cues.
#include <immintrin.h>
static inline int clamp(int x,int n){return x<0?0:x>=n?n-1:x;}
static inline float root(float x){return __builtin_sqrtf(x);}
static inline float sat(float a){return a>2.f?2.f:(a< -2.f?-2.f:a);}
enum { NX=10, NY=16, PX=40, PY=64, CH=16, AREA=NX*NY, F=AREA*CH };
void describe(const unsigned char *p,int W,int H,const float *b,float *dst){
 float lum[PY][PX],norm[AREA],total=0,total2=0;
 const float cx=b[0]+b[2]*.5f,cy=b[1]+b[3]*.5f;
 float dx=(1.08f*b[2]+.32f*b[3])/PX,dy=1.32f*b[3]/PY;
 const float ax=dx*.24f,ay=dy*.24f;
 int xs[PX][2];
 for(int i=0;i<PX;i++){
  float u=cx+(i-19.5f)*dx;
  xs[i][0]=clamp((int)(u-ax),W)*4;
  xs[i][1]=clamp((int)(u+ax),W)*4;
 }
 for(int i=0;i<F;i++)dst[i]=0;
 for(int j=0;j<PY;j++){
  float v=cy+(j-31.5f)*dy;
  const unsigned char *p0=p+4*W*clamp((int)(v-ay),H),*p1=p+4*W*clamp((int)(v+ay),H);
  for(int i=0;i<PX;i++){
   float *d=dst+((j/4)*NX+i/4)*CH;
   const int a=xs[i][0],q=xs[i][1];
   int r=p0[a]+p1[a]+p0[q]+p1[q];
   int g=p0[a+1]+p1[a+1]+p0[q+1]+p1[q+1];
   int bl=p0[a+2]+p1[a+2]+p0[q+2]+p1[q+2];
   float y=(r+2*g+bl)*(1.f/16.f);
   lum[j][i]=y;total+=y;total2+=y*y;
   d[8]+=r-bl;d[9]+=2*g-r-bl;d[10]+=y;d[11]+=y*y;
  }
 }
 // Interpolate the unsigned gradients into two neighbouring angular bins.
 for(int j=1;j<PY-1;j++)for(int i=1;i<PX-1;i++){
  float *d=dst+((j/4)*NX+i/4)*CH;
  float u=lum[j][i+1]-lum[j][i-1],v=lum[j+1][i]-lum[j-1][i];
  float x=__builtin_fabsf(u),y=__builtin_fabsf(v),m=root(x*x+y*y+1.e-6f);
  float a=x>=y?2*y/(x+.001f):4-2*x/(y+.001f);
  if(u*v<0)a=8-a;
  int k=(int)a;
  d[k&7]+=m*(1-(a-k));d[(k+1)&7]+=m*(a-k);
  d[12]+=u;d[13]+=v;
 }
 float avg=total/(PX*PY),scale=1/root(400+total2/(PX*PY)-avg*avg);
 for(int i=0;i<AREA;i++){
  float *d=dst+i*CH,z=0;
  for(int t=0;t<8;t++)z+=d[t]*d[t];
  norm[i]=z;
 }
 for(int i=0;i<AREA;i++){
  float *d=dst+i*CH;
  float n=norm[i]*2+norm[i%NX?i-1:i]+norm[i%NX<NX-1?i+1:i]+
          norm[i>=NX?i-NX:i]+norm[i<AREA-NX?i+NX:i];
  float s=1/root(n+2500);
  for(int t=0;t<8;t++)d[t]=sat(6*d[t]*s)-.45f;
  float l=d[10]/16,q=d[11]/16-l*l;
  d[8]=sat(d[8]*(1.f/3072));d[9]=sat(d[9]*(1.f/3072));
  d[10]=sat((l-avg)*scale);d[11]=sat(root(q>0?q:0)*.05f)-.5f;
  d[12]=sat(d[12]*s*2);d[13]=sat(d[13]*s*2);
  d[14]=sat(root(norm[i])*.006f)-.7f;
  d[15]=sat((l-120)*.012f);
 }
}
