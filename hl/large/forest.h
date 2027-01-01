// The descriptor has four resolutions. Every channel is unsigned and <=127.
#include "../round2/rules.h"
enum {Depth=6, Leaves=64};
typedef struct __attribute__((packed)) {Test q[63]; s8 score[64];} Deep;
typedef struct {unsigned short a,b; s8 cut,op;} Branch;
static inline void pool_cells(byte *bank,const byte *p,int stride){
    for(int y=0;y<8;y++)for(int x=0;x<4;x++){
        const byte *q=p+2*y*stride+32*x;
        byte *r=bank+64*y+16*x;
        for(int k=0;k<16;k++)r[k]=region(q+k,stride);
    }
    for(int i=0;i<512;i++){
        int l=bank[i],r=bank[i^16],d=bank[i^64],f=bank[i^80];
        bank[i+512]=(l+d)>>1;          // 2 x 4 cells
        bank[i+1024]=(l+r)>>1;         // 4 x 2 cells
        bank[i+1536]=(l+d+r+f)>>2;     // 4 x 4 cells
    }
}
static inline Branch decode(Test v){
    unsigned id=v.seed;
    if(id<12)return (Branch){(unsigned short)id,0,v.cut,-1};
    // Intentional modulo 2^32 overflow. Keep both products unsigned.
    unsigned u=id*2654435769u;
    unsigned z=(u^(u>>16))*2246822519u;
    int k=z&15;
    int x=(z>>4)&3,y=(z>>6)&7;
    int tx=(z>>11)&3,ty=(z>>13)&7;
    int mirror=((z>>16)&3)==0;
    if(mirror){tx=3-x;ty=y;}
    if(((z>>16)&3)==1){tx=x;ty=y^1;}
    int mode=(z>>20)&7;
    int level=mode<4?0:mode<6?1:mode-4;
    int second=(mirror&&k<8)?((-k)&7):k;
    int op=(z>>18)&3;
    return (Branch){(unsigned short)(level*512+y*64+x*16+k),
                    (unsigned short)(level*512+ty*64+tx*16+second),v.cut,(s8)op};
}
static inline int decide(const Branch *r,const byte *bank,const int *v){
    if(r->op<0)return v[r->a];
    int a=bank[r->a],b=bank[r->b];
    if(!r->op)return a-60;
    if(r->op==1)return ab(a-b)-24;
    if(r->op==2)return a-b;
    return ((a-b)*64)/(a+b+5);
}
static inline int vote(const Deep *t,const int *attrs,const byte *bank){
    int at=0;
    for(int j=0;j<Depth;j++){
        Branch r=decode(t->q[at]);
        at=at*2+1+(decide(&r,bank,attrs)>r.cut);
    }
    return t->score[at-63];
}
