// Freestanding Linux x86-64 photo detector. All model data is embedded from model.bin.
#include "config.h"
#include "../wide/pyramid.h"
#include "forest.h"
#include "../wide/adjust.h"
__asm__(".pushsection .rodata\n.balign 32\n"
        "trained:\n.incbin \"model.bin\"\n.popsection");
extern const s8 trained[];
typedef struct {Branch q[63];s8 score[64];} Fast;
LOCAL Fast fast[TOTAL];
static void expand(void){
    const Deep *table=(const Deep *)(trained+D);
    for(int i=0;i<TOTAL;i++){
        for(int j=0;j<63;j++)fast[i].q[j]=decode(table[i].q[j]);
        for(int j=0;j<64;j++)fast[i].score[j]=table[i].score[j];
    }
}
// Traverse four independent trees at once to overlap dependent reads.
static __attribute__((noinline)) int sum_votes(int start,int end,const byte *bank,const int *v){
    int sum=0;
    for(int i=start;i<end;i+=4){
        const Fast *t=fast+i;
        int at[4]={};
        for(int j=0;j<Depth;j++)for(int lane=0;lane<4;lane++){
            const Branch *r=t[lane].q+at[lane];
            at[lane]=2*at[lane]+1+(decide(r,bank,v)>r->cut);
        }
        for(int k=0;k<4;k++)sum+=t[k].score[at[k]-63];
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
    byte bank[D];
    pool_cells(bank,p,16*L);
    int sum=sum_votes(0,16,bank,v);
    if(sum+((b.score-220000)>>12)<EARLY)return;
    sum+=sum_votes(16,96,bank,v);
    if(sum+((b.score-220000)>>11)<PROBE)return;
    sum+=sum_votes(96,NT,bank,v);
    int s=sum*1024/MODELS+(((b.score-220000)*PRIOR)>>3)+BIAS*b.h+SMALL*(b.h<75);
    if(s<CUTOFF)return;
    int edges[4]={0};
    if(MIX)for(int i=0;i<4;i++)edges[i]=sum_votes(NT+72*i,NT+72*i+72,bank,v);
    adjust(&b.x,&b.y,&b.w,&b.h,m->width,m->height,edges,MIX,WIDEN,TRIM,TOP);
    b.score=s;
    propose(b);
}
#ifdef AGREE
#include "consensus.h"
LOCAL Box raw[LIMIT];
#endif
static void suppress(void){
#ifdef AGREE
    int n=count;
    for(int j=0;j<n;j++)raw[j]=proposals[j];
    count=0;
    for(int j=0;j<n;j++){
        Box b=consensus(raw[j],raw,n,AGREE,BONUS,BLEND);
        if(b.score>=FINAL)propose(b);
    }
#endif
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
