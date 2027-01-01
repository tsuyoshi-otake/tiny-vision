// AVX2 HOG with the same integer features, geometry and dot products as round2.
// Keep GCC's automatic loop vectorizer out of channels: the hot paths use
// explicit intrinsics and generic loop versioning adds unnecessary code.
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

static __attribute__((noinline,noclone,optimize("no-tree-vectorize"))) void channels(int pitch,int nx,int ny,const byte *img,int width){
    int w=nx*5, h=ny*5;
    // For pitch <= 1 pixel the averaged rectangle is always just one pixel.
    if(pitch<=256){
        byte map[R+16],row[M+16];
        _mm_storeu_si128((__m128i*)(row+width),_mm_setzero_si128());
        for(int x=0;x<w;x++)map[x]=(x*pitch>>8)-(((x&-16)*pitch)>>8);
        int previous=-1;
        for(int y=0;y<h;y++){
            int source=(y*pitch)>>8;
            if(source!=previous){
                const byte *rgb=img+4*width*source;
                int x=0;
                const __m128i factors=_mm_set1_epi32(0x10201);
                for(;x+16<=width;x+=16){
                    const __m128i *p=(const __m128i*)(rgb+x*4);
                    __m128i a=_mm_maddubs_epi16(_mm_loadu_si128(p),factors);
                    __m128i b=_mm_maddubs_epi16(_mm_loadu_si128(p+1),factors);
                    __m128i c=_mm_maddubs_epi16(_mm_loadu_si128(p+2),factors);
                    __m128i d=_mm_maddubs_epi16(_mm_loadu_si128(p+3),factors);
                    a=_mm_srli_epi16(_mm_hadd_epi16(a,b),2);
                    c=_mm_srli_epi16(_mm_hadd_epi16(c,d),2);
                    _mm_storeu_si128((__m128i*)(row+x),_mm_packus_epi16(a,c));
                }
                for(;x<width;x++){
                    const byte *q=rgb+4*x;
                    row[x]=(q[0]+2*q[1]+q[2])>>2;
                }
                previous=source;
            }
            int x=0;
            for(;x+16<=w;x+=16){
                __m128i pixels=_mm_loadu_si128((const __m128i*)(row+(x*pitch>>8)));
                __m128i index=_mm_loadu_si128((const __m128i*)(map+x));
                _mm_storeu_si128((__m128i*)(gray+y*R+x),_mm_shuffle_epi8(pixels,index));
            }
            for(;x<w;x++)gray[y*R+x]=row[x*pitch>>8];
        }
    }else if(pitch<=4096){
        // Each side length is floor(pitch/256) or one more. Cache the two
        // possible reciprocals per column. With area d <= 256 and sum s <=
        // 255*d, ceil(2^24/d)*s/2^24 differs from s/d by less than 1/d.
        // It has the exact same floor and its numerator fits in uint32.
        int offsets[R];
        unsigned inv[2][R];
        for(int x=0;x<w;x++){
            int c=x*pitch>>8, d=(x+1)*pitch>>8;
            offsets[x]=d;
            for(int q=0;q<2;q++){
                unsigned area=(d-c)*((pitch>>8)+q);
                inv[q][x]=((1<<24)+area-1)/area;
            }
        }
        for(int y=0;y<h;y++){
            int a=y*pitch>>8,b=(y+1)*pitch>>8;
            const unsigned *scale=inv[b-a-(pitch>>8)];
            const int *top=sat+a*S,*bottom=sat+b*S;
            int prior=0;
            for(int x=0;x<w;x++){
                int d=offsets[x];
                int next=bottom[d]-top[d];
                gray[y*R+x]=((next-prior)*scale[x])>>24;
                prior=next;
            }
        }
    }else{
        // Outside the scan schedule (ny < 10). Retain exact general behavior.
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int a=y*pitch>>8,b=(y+1)*pitch>>8,c=x*pitch>>8,d=(x+1)*pitch>>8;
            gray[y*R+x]=(sat[b*S+d]-sat[b*S+c]-sat[a*S+d]+sat[a*S+c])/((b-a)*(d-c));
        }
    }
    // Interpolate gradients between adjacent directions and cell centres.
    // Process three complete five-pixel cells using the first 15 of 16 lanes.
    // The four spatial weights occupy separate 16-bit lanes of a 64-bit
    // word. A source cell contributes at most 255*15*15=57375 to any one
    // destination and direction, so the sums never carry into another lane.
    for(int y=2;y<h-2;y++) {
      Pack *q=votes+((y-2)/5+1)*L+1;
      int fy=(y-2)%5;
      U high=(5-fy)+((U)fy<<32);
      int x=2;
      for(;x+15<=w-2;x+=15,q+=3){
        const byte *src=gray+y*R+x;
        __m256i dx=_mm256_sub_epi16(
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src+1))),
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src-1))));
        __m256i dy=_mm256_sub_epi16(
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src+R))),
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src-R))));
        __m256i a=_mm256_abs_epi16(dx),b=_mm256_abs_epi16(dy);
        __m256i m=_mm256_max_epi16(a,b),f=_mm256_slli_epi16(_mm256_min_epi16(a,b),1);
        __m256i k=_mm256_cmpgt_epi16(f,m),vert=_mm256_cmpgt_epi16(b,a);
        f=_mm256_sub_epi16(f,_mm256_and_si256(k,m));
        __m256i neg=_mm256_xor_si256(_mm256_xor_si256(dx,dy),vert);
        __m256i dir=_mm256_or_si256(_mm256_srai_epi16(neg,15),_mm256_set1_epi16(1));
        __m256i j=_mm256_add_epi16(_mm256_and_si256(vert,_mm256_set1_epi16(4)),_mm256_and_si256(k,dir));
        __m256i idx=_mm256_or_si256(_mm256_and_si256(j,_mm256_set1_epi16(7)),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_add_epi16(j,dir),_mm256_set1_epi16(7)),8));
        __m256i val=_mm256_or_si256(_mm256_sub_epi16(m,f),_mm256_slli_epi16(f,8));
        byte bins[32],votes2[32];
        _mm256_storeu_si256((__m256i*)bins,idx);
        _mm256_storeu_si256((__m256i*)votes2,val);
        // Keep the scatter in byte loads. GCC otherwise emits a chain
        // of vector-to-scalar extractions for these 30 variable bins.
        volatile byte *bb=bins,*vv=votes2;
        #pragma GCC unroll 15
        for(int i=0;i<15;i++){
            U z=(5+(i%5)*65535)*high;
            q[i/5].v[bb[i*2]]+=vv[i*2]*z;
            q[i/5].v[bb[i*2+1]]+=vv[i*2+1]*z;
        }
      }
      for(int lane=0;x<w-2;x++,lane++){
        byte *p=gray+y*R+x;
        int dx=p[1]-p[-1],dy=p[R]-p[-R];
        int a=ab(dx),b=ab(dy),m=hi(a,b),f=2*lo(a,b);
        int k=f>m;
        f-=k*m;
        // Reverse the interpolation direction when |dy| > |dx|.
        int dir=1|((dx^dy^(a-b))>>31);
        int j=(((a-b)>>31)&4)+dir*k;
        U z=(5+(lane%5)*65535)*high;
        q[lane/5].v[j&7]+=(m-f)*z;
        q[lane/5].v[(j+dir)&7]+=f*z;
      }
    }
    for(int y=0;y<=ny;y++)for(int x=0;x<=nx;x++){
        Pack *v=votes+(y+1)*L+x+1;
        Hist *q=hist+(y+1)*L+x+1;
        // Gather one spatial lane per neighboring cell. Interleave bins
        // 0..3 with 4..7, sum in 32-bit lanes, then restore their order.
        __m256i accum=_mm256_setzero_si256();
        #pragma GCC unroll 4
        for(int k=0;k<4;k++){
            Pack *src=v-((k>>1)*L+(k&1));
            __m256i a=_mm256_loadu_si256((const __m256i*)src->v);
            __m256i b=_mm256_loadu_si256((const __m256i*)(src->v+4));
            __m256i lane=_mm256_set1_epi64x(0x8080808080800100ULL+0x0202*k);
            lane=_mm256_add_epi8(lane,_mm256_set_epi64x(0x0808,0,0x0808,0));
            __m256i lower=_mm256_shuffle_epi8(a,lane);
            __m256i upper=_mm256_shuffle_epi8(b,_mm256_slli_epi64(lane,32));
            accum=_mm256_add_epi32(accum,_mm256_blend_epi32(lower,upper,0xaa));
        }
        accum=_mm256_permutevar8x32_epi32(accum,_mm256_setr_epi32(0,2,4,6,1,3,5,7));
        _mm256_storeu_si256((__m256i*)q->a,accum);
        __m128i halves=_mm_add_epi32(_mm256_castsi256_si128(accum),_mm256_extracti128_si256(accum,1));
        halves=_mm_add_epi32(halves,_mm_srli_si128(halves,8));
        q->sum=_mm_cvtsi128_si32(_mm_add_epi32(halves,_mm_srli_si128(halves,4)));
        // Last use of this cell. Every written cell is cleared exactly once.
        _mm256_storeu_si256((__m256i*)v[-L-1].v,_mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)(v[-L-1].v+4),_mm256_setzero_si256());
    }
    // Cross-shaped contrast normalization. Zero halo outside the active image.
    for(int y=-PAD;y<ny+PAD;y++)for(int x=-PAD;x<nx+PAD;x++){
        byte *p=feat+((y+PAD)*L+x+PAD)*16;
        if((unsigned)x>=(unsigned)nx||(unsigned)y>=(unsigned)ny){
            _mm_storeu_si128((__m128i*)p,_mm_setzero_si128());
            continue;
        }
        Hist *q=hist+(y+1)*L+x+1;
        int energy=3300+q->sum+q[1].sum+q[L].sum;
        energy+=q[-1].sum;
        energy+=q[-L].sum;
        int scale=(1<<29)/energy;
        __m256i bins=_mm256_loadu_si256((const __m256i*)q);
        bins=_mm256_srli_epi32(_mm256_mullo_epi32(bins,_mm256_set1_epi32(scale)),18);
        __m128i halves=_mm_packus_epi32(_mm256_castsi256_si128(bins),_mm256_extracti128_si256(bins,1));
        _mm_storel_epi64((__m128i*)p,_mm_min_epu8(_mm_packus_epi16(halves,halves),_mm_set1_epi8(120)));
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
