// Offline differential test. Run from this directory after building model.bin.
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#define _start detector_start
#include "detect.c"
#undef _start
static byte compact[D],wide[16*16*L],train_bank[D],test_bank[D];
int main(void){
    _Static_assert(sizeof(unsigned)==4,"32-bit unsigned multiplication required");
    _Static_assert(sizeof(Deep)==253,"unexpected layout");
    unsigned state=123;
    int attr[12]={-33,42,48,-15,8,26,12,10,-1,22,9,33};
    expand();
    int branches=0,wrapped=0;
    const Deep *t=(const Deep *)(trained+D);
    for(int k=0;k<TOTAL;k++)for(int q=0;q<63;q++){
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
        pool_cells(train_bank,compact,128);
        pool_cells(test_bank,wide,L*16);
        for(int j=0;j<D;j++)assert(train_bank[j]==test_bank[j]);
        for(unsigned id=0;id<65536;id++){
            Test test={(unsigned short)id,0};
            Branch b=decode(test);
            unsigned w=(uint32_t)((uint64_t)id*2654435769u);
            unsigned z=(uint32_t)((uint64_t)(w^(w>>16))*2246822519u);
            if(id<12)assert(decide(&b,test_bank,attr)==attr[id]);
            else{
                int m=(z>>20)&7,level=m<4?0:m<6?1:m-4;
                assert(b.a==level*512+((z>>6)&7)*64+((z>>4)&3)*16+(z&15));
                assert(b.op==((z>>18)&3) && b.b<D);
            }
        }
        for(int k=0;k<TOTAL;k+=4){
            int ref=0;
            for(int j=0;j<4;j++)ref+=vote(t+k+j,attr,train_bank);
            assert(ref==sum_votes(k,k+4,test_bank,attr));
        }
    }
    printf("{\"seedChecks\":1048576,\"trees\":%d,\"branches\":%d,\"wrappingBranches\":%d,\"leafChecks\":%d}\n",
           TOTAL,63*TOTAL,wrapped,16*TOTAL);
}
