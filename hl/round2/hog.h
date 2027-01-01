// Integer HOG pyramid. The offline miner includes exactly this feature extractor.
#include <immintrin.h>
typedef unsigned char byte;
typedef signed char s8;
enum { M=640, S=M+1, R=1220, L=264, PAD=8, W=8, H=16, D=W*H*16, LIMIT=256 };
typedef struct { int a[8], sum; } Hist;
typedef struct { int x,y,w,h,score; } Box;
typedef struct { int count; Box b[LIMIT]; } Output;
#ifdef TRAIN
#define LOCAL static thread_local
#else
#define LOCAL static
#endif
LOCAL int sat[S*S];
LOCAL byte gray[R*R], feat[L*L*16];
LOCAL Hist hist[L*L];
typedef unsigned long U;
typedef struct {U v[8];} Pack;
LOCAL Pack votes[L*L];
LOCAL Output out;
static inline int lo(int a,int b){return a<b?a:b;}
static inline int hi(int a,int b){return a>b?a:b;}
static inline int ab(int x){return x<0?-x:x;}

static __attribute__((noinline,noclone,optimize("Oz"))) void channels(int pitch,int nx,int ny,const byte *img,int width){
    int w=nx*5, h=ny*5;
    // Average source pixels in disjoint rectangles on this scale.
    for(int y=0;y<h;y++){
        int a=y*pitch>>8, b=(y+1)*pitch>>8;
        if(a==b)b++;
        for(int x=0;x<w;x++){
            int c=x*pitch>>8, d=(x+1)*pitch>>8;
            if(c==d)d++;
            gray[y*R+x]=(sat[b*S+d]-sat[b*S+c]-sat[a*S+d]+sat[a*S+c])/((b-a)*(d-c));
        }
    }
    // Interpolate each gradient between adjacent directions and cell centres.
    for(int y=2;y<h-2;y++) {
      Pack *q=votes+((y-2)/5+1)*L+1;
      int fy=(y-2)%5;
      for(int x=2,fx=0;x<w-2;x++){
        if(fx>=5*65535){fx=0;q++;}
        byte *p=gray+y*R+x;
        int dx=p[1]-p[-1],dy=p[R]-p[-R];
        int a=ab(dx),b=ab(dy),m=hi(a,b),f=2*lo(a,b);
        int k=f>m;
        f-=k*m;
        // Reverse the interpolation direction when |dy| > |dx|.
        int dir=1|((dx^dy^(a-b))>>31);
        int j=(((a-b)>>31)&4)+dir*k;
        // Weight (5-phase) + phase*65536 advances by 65535.
        // The four packed 16-bit weights are the outer product of x and y.
        // Each 5x5 source cell contributes <= 255*15*15=57375 per
        // direction per lane, so additions cannot carry across lanes.
        int u=fx;fx+=65535;
        U z=(5+u)*((5-fy)+((U)fy<<32));
        q->v[j&7]+=(m-f)*z;
        q->v[(j+dir)&7]+=f*z;
      }
    }
    for(int y=0;y<=ny;y++)for(int x=0;x<=nx;x++){
        Pack *v=votes+(y+1)*L+x+1;
        Hist *q=hist+(y+1)*L+x+1;int sum=0;
        for(int k=0;k<8;k++){
            sum+=(q->a[k]=(unsigned short)v->v[k]+(unsigned short)(v[-1].v[k]>>16)
                +(unsigned short)(v[-L].v[k]>>32)+(unsigned short)(v[-L-1].v[k]>>48));
            // Last use, at lower right. This clears every written cell,
            // including when the following level has different dimensions.
            v[-L-1].v[k]=0;
        }
        q->sum=sum;
    }
    // Cross-shaped contrast normalization. Zero halo outside the active image.
    for(int y=-PAD;y<ny+PAD;y++)for(int x=-PAD;x<nx+PAD;x++){
        byte *p=feat+((y+PAD)*L+x+PAD)*16;
        if((unsigned)x>=(unsigned)nx||(unsigned)y>=(unsigned)ny){
            *(unsigned long *)(void*)p=*(unsigned long *)(void*)(p+8)=0;
            continue;
        }
        Hist *q=hist+(y+1)*L+x+1;
        int energy=3300+q->sum+q[1].sum+q[L].sum;
        energy+=q[-1].sum;
        energy+=q[-L].sum;
        int scale=(1<<29)/energy;
        for(int k=0;k<8;k++)p[k]=lo(120,q->a[k]*scale>>18);
        // Eight non-directional channels: strength, luminance, chroma, local contrast.
        int row=((y*5+2)*pitch)>>8, col=((x*5+2)*pitch)>>8;
        const byte *rgb=img+4*(width*row+col);
        int r=rgb[0],g=rgb[1],b=rgb[2];
        const byte *v=gray+(y*5+2)*R+x*5+2;
        int a=2*v[0]-v[2]-v[-2];
        int c=2*v[0]-v[2*R]-v[-2*R];
        p[8]=lo(120,q->sum/280);
        p[9]=v[0]/2;
        p[10]=lo(120,hi(r,hi(g,b))-lo(r,lo(g,b)));
        p[11]=lo(120,hi(0,60+2*(r-g)));
        p[12]=lo(120,hi(0,60+r-b));
        p[13]=lo(120,hi(0,60+2*g-r-b));
        p[14]=lo(120,ab(a+c));
        p[15]=lo(120,ab(a-c));
    }
}
static inline int dot(const byte *p,const s8 *weight,int rows){
    __m256i v=_mm256_setzero_si256();
    for(int y=0;y<rows;y++,p+=L*16,weight+=128){
        for(int x=0;x<128;x+=32){
            __m256i a=_mm256_loadu_si256((const __m256i *)(p+x));
            __m256i b=_mm256_loadu_si256((const __m256i *)(weight+x));
            __m256i s=_mm256_maddubs_epi16(a,b);
            v=_mm256_add_epi32(v,_mm256_madd_epi16(s,_mm256_set1_epi16(1)));
        }
    }
    __m128i r=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    r=_mm_hadd_epi32(r,r);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(r,r));
}
// The window's centre lies at (cx,cy), measured in cells.
static inline Box box(int cx,int cy,int step,int bw,int bh,int width,int height){
    int x=hi(0,((2*cx-bw)*step+256)>>9);
    int y=hi(0,((2*cy-bh)*step+256)>>9);
    return (Box){x,y,lo(width,((2*cx+bw)*step+256)>>9)-x,
        lo(height,((2*cy+bh)*step+256)>>9)-y,0};
}
