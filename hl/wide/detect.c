// Freestanding Linux x86-64 photo detector. All model data is embedded from model.bin.
#include "config.h"
#include "pyramid.h"
#include "forest.h"
#include "adjust.h"
__asm__(".pushsection .rodata\n.balign 32\n"
        "trained:\n.incbin \"model.bin\"\n.popsection");
extern const s8 trained[];
typedef struct {unsigned short a,b; s8 cut,op;} Branch;
typedef struct {Branch q[15];s8 score[16];} Fast;
LOCAL Fast fast[TOTAL];
static inline Branch decode(Test v){
    unsigned id=v.seed;
    // Expand once per process. Multiplication wraps mod 2^32, exactly as in fit.
    unsigned u=id*2654435769u;
    if(id<12)return (Branch){id,0,v.cut,-1};
    int x=(u>>21)&96,y=(u>>28)&14,k=(u>>16)&15;
    int tx=(u>>2)&96,ty=(u>>10)&14;
    if(id&32768){
        if(u&4){ty=y;tx=96-x;}else{ty=y^2;tx=x;}
    }
    return (Branch){y*L*16+x+k,ty*L*16+tx+k,v.cut,u&3};
}
static void expand(void){
    const Deep *table=(const Deep *)(trained+D);
    for(int i=0;i<TOTAL;i++){
        for(int j=0;j<15;j++)fast[i].q[j]=decode(table[i].q[j]);
        for(int j=0;j<16;j++)fast[i].score[j]=table[i].score[j];
    }
}
static inline int decide(const Branch *r,const byte *p,const int *v){
    if(r->op<0)return v[r->a];
    int a=region(p+r->a,L*16);
    if(!r->op)return a-60;
    int b=region(p+r->b,L*16);
    if(r->op==1)return ab(a-b)-32;
    if(r->op==2)return a-b;
    return ((a-b)*64)/(a+b+5);
}
static __attribute__((noinline)) int sum_votes(int start,int end,const byte *p,const int *v){
    int sum=0;
    for(int i=start;i<end;i++){
        const Fast *f=&fast[i];
        int at=0;
        for(int j=0;j<4;j++){
            const Branch *r=f->q+at;
            at=2*at+1+(decide(r,p,v)>r->cut);
        }
        sum+=f->score[at-15];
    }
    return sum;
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
static void candidate(const byte *p,Meta *m){
    int v[12];
    attributes(m,v);
    Box b=m->b;
    int sum=sum_votes(0,32,p,v);
    if(sum+((b.score-220000)>>12)<EARLY)return;
    sum+=sum_votes(32,NT,p,v);
    int s=sum*1024/MODELS+(((b.score-220000)*PRIOR)>>3)+BIAS*b.h+SMALL*(b.h<75);
    if(s<CUTOFF)return;
    int edges[4]={0};
    if(MIX)for(int i=0;i<4;i++)edges[i]=sum_votes(NT+48*i,NT+48*i+48,p,v);
    adjust(&b.x,&b.y,&b.w,&b.h,m->width,m->height,edges,MIX,WIDEN,TRIM,TOP);
    b.score=s;
    propose(b);
}
static void suppress(void){
    for(int i=0;i<count;i++){
        Box b=proposals[i];
        int j=0;
        for(;j<out.count;j++){
            Box a=out.b[j];
            int x=hi(0,lo(a.x+a.w,b.x+b.w)-hi(a.x,b.x));
            int y=hi(0,lo(a.y+a.h,b.y+b.h)-hi(a.y,b.y));
            if((100+NMS)*x*y>=NMS*(a.w*a.h+b.w*b.h))break;
        }
        if(j==out.count)out.b[out.count++]=b;
    }
}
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
        pyramid(frame,w,h,trained);
        suppress();
        transfer(1,&out,4+sizeof(Box)*out.count,0);
    }
}
