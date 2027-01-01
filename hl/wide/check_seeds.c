// Offline differential test. Run from this directory after building model.bin.
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#define _start detector_start
#include "detect.c"
#undef _start
static byte compact[D],wide[16*16*L];
int main(void){
    _Static_assert(sizeof(unsigned)==4,"32-bit unsigned multiplication required");
    _Static_assert(sizeof(Deep)==61,"unexpected layout");
    unsigned state=123;
    int attr[12]={-33,42,48,-15,8,26,12,10,-1,22,9,33};
    expand();
    int branches=0,wrapped=0;
    const Deep *t=(const Deep *)(trained+D);
    for(int k=0;k<TOTAL;k++)for(int q=0;q<15;q++){
        unsigned id=t[k].q[q].seed;
        if(id>=12)branches++;
        if(id>=12 && (uint64_t)id*2654435769u>UINT32_MAX)wrapped++;
    }
    assert(wrapped>0 && wrapped==branches);
    for(int pass=0;pass<16;pass++){
        for(int y=0;y<16;y++)for(int x=0;x<128;x++){
            state=state*1664525u+1013904223u;
            compact[128*y+x]=wide[16*L*y+x]=state>>25;
        }
        for(unsigned id=0;id<65536;id++){
            Test test={(unsigned short)id,0};
            Branch b=decode(test);
            assert(decide(&b,wide,attr)==value(id,attr,compact,128));
        }
        for(int k=0;k<TOTAL;k++){
            assert(vote(t+k,attr,compact,128)==sum_votes(k,k+1,wide,attr));
        }
    }
    printf("{\"seedChecks\":1048576,\"trees\":%d,\"branches\":%d,\"wrappingBranches\":%d,\"leafChecks\":%d}\n",
           TOTAL,15*TOTAL,wrapped,16*TOTAL);
}
