// Freestanding Linux x86-64 photo detector. All model data is in model.h.
#include "config.h"
#include "pyramid.h"
#include "rules.h"
#include "model.h"
LOCAL s8 weights[D];
typedef struct __attribute__((packed,may_alias)) {unsigned short w;} Word;
static void expand(void){
    // Decode 1024 signed six-bit coefficients. Reflect the HOG directions.
    for(int k=0;k<D/2;k++){
        int j=k/64*128+k%64;
        unsigned u=((const Word *)(packed+((k*6)>>3)))->w;
        int a=(u>>((k*6)&7))&63;
        weights[j]=weights[(j&8)?(j^112):(((j^112)&~7)|((-j)&7))]=(a^32)-32;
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
static void candidate(const byte *p,Meta *m){
    int v[12];
    attributes(m,v);
    Box b=m->b;
    int stage=0;
    for(int i=0;i<NT;i++){
        stage+=leaf(trees+i,v,p,L*16);
        if(i==EARLY-1 && b.score+stage*1024<REJECT)return;
    }
    int s=b.score*GAIN+stage*2048+BIAS*b.h+SMALL*(b.h<75);
    if(s<CUTOFF)return;
    // Predict a separate shape for narrow, regular, seated and partial silhouettes.
    int kind=leaf(&shape,v,p,L*16);
    int dx=(b.w*grow[kind])>>5;
    int right=lo(m->width,b.x+b.w+dx);
    b.x=hi(0,b.x-dx);
    b.w=right-b.x;
    b.h-=b.h*trim[kind]>>5;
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
        pyramid(frame,w,h,weights);
        suppress();
        transfer(1,&out,4+sizeof(Box)*out.count,0);
    }
}
