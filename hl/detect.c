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
LOCAL Output out;
static inline int lo(int a,int b){return a<b?a:b;}
static inline int hi(int a,int b){return a>b?a:b;}
static inline int ab(int x){return x<0?-x:x;}

static void channels(int pitch,int nx,int ny,const byte *img,int width){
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
    for(int y=0;y<=ny;y++){
        for(int x=0;x<=nx;x++) hist[y*L+x]=(Hist){};
    }
    // Interpolate each gradient between adjacent directions and cell centres.
    for(int y=2;y<h-2;y++) for(int x=2;x<w-2;x++){
        byte *p=gray+y*R+x;
        int dx=p[1]-p[-1],dy=p[R]-p[-R];
        int a=ab(dx),b=ab(dy),m=hi(a,b),f=2*lo(a,b);
        int k=f>m;
        f-=k*m;
        int sign=(dx^dy)<0?-1:1;
        int dir=a<b?-sign:sign;
        int j=(a<b?4:0)+dir*k;
        int fx=(x+3)%5,fy=(y+3)%5;
        Hist *q=hist+((y+3)/5-1)*L+(x+3)/5-1;
        #pragma GCC unroll 4
        for(int t=0;t<4;t++){
            int z=((t&1)?fx:5-fx)*((t&2)?fy:5-fy);
            Hist *r=q+(t>>1)*L+(t&1);
            r->a[j&7]+=(m-f)*z;
            r->a[(j+dir)&7]+=f*z;
            r->sum+=m*z;
        }
    }
    // Cross-shaped contrast normalization. Zero halo outside the active image.
    for(int y=-PAD;y<ny+PAD;y++)for(int x=-PAD;x<nx+PAD;x++){
        byte *p=feat+((y+PAD)*L+x+PAD)*16;
        if((unsigned)x>=(unsigned)nx||(unsigned)y>=(unsigned)ny){
            *(unsigned long *)(void*)p=*(unsigned long *)(void*)(p+8)=0;
            continue;
        }
        Hist *q=hist+y*L+x;
        int energy=3300+q->sum+q[1].sum+q[L].sum;
        if(x)energy+=q[-1].sum;
        if(y)energy+=q[-L].sum;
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
#ifdef TRAIN
static void sweep(int,int,int,int,int);
#else
#include "model.h"
// Store exactly one half of each symmetric template row.
static s8 weights[D];
static void expand(void){
    for(int k=0;k<D/2;k++){
        int j=k/64*128+k%64;
        weights[j]=weights[(j&8)?(j^112):(((j^112)&~7)|((-j)&7))]=left[k];
    }
}
LOCAL Box proposals[LIMIT];
LOCAL int count;
static void propose(Box b){
    int n=count;
    if(n==LIMIT&&b.score<=proposals[n-1].score)return;
    if(n<LIMIT)count++;
    else n--;
    while(n&&proposals[n-1].score<b.score){
        proposals[n]=proposals[n-1];n--;
    }
    proposals[n]=b;
}
static void sweep(int nx,int ny,int step,int width,int height){
    for(int cy=5;cy<=ny-5;cy++)for(int cx=2;cx<=nx-2;cx++){
        const byte *p=feat+((cy+PAD-H/2)*L+cx+PAD-W/2)*16;
        int score=dot(p,weights,H);
        // 140*640 < 105000, so this early rejection cannot remove a hit.
        if(score>=THRESHOLD-105000){
            Box b=box(cx,cy,step,5,12,width,height);
            score+=140*b.h-20000*ab(2*b.y+b.h-height)/height;
            if(score>=THRESHOLD){b.score=score;propose(b);}
        }
    }
}
static void suppress(void){
    for(int i=0;i<count;i++){
        Box b=proposals[i];
        int j=0;
        for(;j<out.count;j++){
            Box a=out.b[j];
            int x=hi(0,lo(a.x+a.w,b.x+b.w)-hi(a.x,b.x));
            int y=hi(0,lo(a.y+a.h,b.y+b.h)-hi(a.y,b.y));
            if(14*x*y>=4*(a.w*a.h+b.w*b.h))break;
        }
        if(j==out.count)out.b[out.count++]=b;
    }
}
#endif
static void pyramid(const byte *rgba,int width,int height){
    for(int y=1;y<=height;y++){
        int s=0;
        for(int x=1;x<=width;x++,rgba+=4){
            s+=(rgba[0]+2*rgba[1]+rgba[2])>>2;
            sat[y*S+x]=sat[(y-1)*S+x]+s;
        }
    }
    // Training samples around 46, 60 and 68 pixels. At deployment the first
    // two small scales are replaced with one at about 49 pixels.
#ifdef TRAIN
    for(int pitch=196;;pitch=(pitch*(pitch<245?333:292)+128)>>8){
#else
    for(int pitch=210;;pitch=pitch<255?291:(pitch*292+128)>>8){
#endif
        int step=pitch*5;
        int nx=(width<<8)/step,ny=(height<<8)/step;
        if(ny<10||nx<4)break;
        channels(pitch,nx,ny,rgba-4*width*height,width);
        sweep(nx,ny,step,width,height);
    }
}
#ifndef TRAIN
LOCAL byte frame[M*M*4];
static __attribute__((noreturn)) void stop(int status){
    __asm__ volatile("syscall"::"a"(60),"D"(status):"rcx","r11","memory");
    __builtin_unreachable();
}
static void transfer(int fd,void *p,int size,int header){
    while(size){
        long n;
        __asm__ volatile("syscall":"=a"(n):"a"(fd),"D"(fd),"S"(p),"d"(size):"rcx","r11","memory");
        if(n<=0)stop(n||!header||p!=(void*)frame);
        size-=n; p=(byte*)p+n;
    }
}
__attribute__((noreturn,force_align_arg_pointer)) void _start(void){
    expand();
    for(;;){
        transfer(0,frame,8,1);
        unsigned w=((unsigned *)(void*)frame)[0],h=((unsigned *)(void*)frame)[1];
        if(w-1>=M||h-1>=M)stop(2);
        transfer(0,frame,w*h*4,0);
        count=out.count=0;
        pyramid(frame,w,h);
        suppress();
        transfer(1,&out,4+sizeof(Box)*out.count,0);
    }
}
#endif
