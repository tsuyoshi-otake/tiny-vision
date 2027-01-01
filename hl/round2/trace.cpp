// Development-only instrumentation, not linked into the shipped detector.
#include <vector>
#include <cstring>
#include "config.h"
#include "pyramid.h"
#include "rules.h"
#include "model.h"
struct Trace { int x,y,w,h,prior,early,score,kind; };
static std::vector<Trace> rows;
static void candidate(const byte *p,Meta *m){
    int v[12],sum=0,early=0;
    attributes(m,v);
    Box b=m->b;
    for(int i=0;i<NT;i++){
        sum+=leaf(trees+i,v,p,L*16);
        if(i==EARLY-1)early=b.score+sum*1024;
    }
    int s=b.score*GAIN+sum*2048+BIAS*b.h+SMALL*(b.h<75);
    int k=leaf(&shape,v,p,L*16);
    rows.push_back({b.x,b.y,b.w,b.h,b.score,early,s,k});
}
extern "C" int trace(const byte *image,int w,int h,Trace **data){
    s8 weights[D];
    for(int k=0;k<D/2;k++){
        int j=k/64*128+k%64;
        int at=k*6/8;
        int a=((packed[at]+256*packed[at+1])>>(k*6%8))&63;
        weights[j]=weights[(j&8)?(j^112):(((j^112)&~7)|((-j)&7))]=(a^32)-32;
    }
    rows.clear();
    pyramid(image,w,h,weights);
    *data=rows.data();
    return rows.size();
}
