// Training and deployment share the exact 6-bit scan and candidate geometry.
#include "hog.h"
typedef struct { Box b; int raw, width, height, part[4]; } Meta;
static void candidate(const byte *p,Meta *m);
static void pyramid(const byte *image,int width,int height,const s8 *weights){
    const byte *rgba=image;
    for(int y=1;y<=height;y++){
        int s=0;
        for(int x=1;x<=width;x++,rgba+=4){
            s+=(rgba[0]+2*rgba[1]+rgba[2])>>2;
            sat[y*S+x]=sat[(y-1)*S+x]+s;
        }
    }
    for(int pitch=FIRST;;pitch=
#if defined(FINE) && FINE
        pitch==FIRST?FINE:
#endif
        pitch<240?NEXT:(pitch*292+128)>>8){
        int step=pitch*5, nx=(width<<8)/step, ny=(height<<8)/step;
        if(ny<10||nx<4)break;
        channels(pitch,nx,ny,image,width);
        for(int cy=5;cy<=ny-5;cy++)for(int cx=2;cx<=nx-2;cx++){
            const byte *p=feat+((cy+PAD-8)*L+cx+PAD-4)*16;
            int s=4*dot(p,weights,H);
            if(s+140*((12*step+255)>>8)<GATE)continue;
            Box b=box(cx,cy,step,5,12,width,height);
            b.score=s+140*b.h-20000*ab(2*b.y+b.h-height)/height;
            if(b.score<GATE)continue;
            Meta m={b,s,width,height,{0}};
            // Four spatial tests for head, shoulders, torso and legs, with context.
            m.part[0]=4*dot(p,weights,4);
            m.part[1]=4*dot(p+4*L*16,weights+4*128,3);
            m.part[2]=4*dot(p+7*L*16,weights+7*128,4);
            m.part[3]=s-m.part[0]-m.part[1]-m.part[2];
            candidate(p,&m);
        }
    }
}
