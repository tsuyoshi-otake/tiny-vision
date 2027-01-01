// Depth-four integer boosted trees. Row-major heap order, 61 bytes per tree.
#include "../round2/rules.h"
enum { Depth=4, Leaves=1<<Depth };
typedef struct __attribute__((packed)) { Test q[Leaves-1]; s8 score[Leaves]; } Deep;
static inline int value(unsigned id,const int *attr,const byte *p,int stride){
    if(id<12)return attr[id];
    // Unsigned overflow is intentional and reproducible in both C and C++.
    // Unlike a table of offsets, the same seed works with any row stride.
    unsigned u=id*2654435769u;
    int k=(u>>16)&15;
    int y=(u>>28)&14,x=(u>>21)&96;
    int ty=(u>>10)&14,tx=(u>>2)&96;
    if(id&32768){
        // Compare to the midline reflection or the vertically adjacent patch.
        if(u&4){ty=y;tx=96-x;}else{ty=y^2;tx=x;}
    }
    int a=region(p+y*stride+x+k,stride);
    int b=region(p+ty*stride+tx+k,stride);
    if((u&3)==0)return a-60;
    if((u&3)==1)return ab(a-b)-32;
    if((u&3)==2)return a-b;
    return ((a-b)*64)/(a+b+5);
}
static inline int vote(const Deep *t,const int *attrs,const byte *p,int stride){
    int at=0;
    for(int d=0;d<Depth;d++){
        Test v=t->q[at];
        at=at*2+1+(value(v.seed,attrs,p,stride)>v.cut);
    }
    return t->score[at-(Leaves-1)];
}
