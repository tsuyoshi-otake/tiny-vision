// Offline only. Keep a bounded heap of the most plausible training windows.
#include <algorithm>
#include <cstring>
#include <vector>
#define TRAIN
#define FIRST 188
#define NEXT 255
#define GATE 140000
#include "pyramid.h"
struct Window {Meta m; byte cells[D];};
struct Entry {int score,index; bool operator<(const Entry &b) const{
    return score!=b.score?score>b.score:index<b.index;
}};
static thread_local std::vector<Entry> heap;
static thread_local Window *array;
static thread_local int limit;
static void candidate(const byte *p,Meta *m){
    int at=heap.size();
    if(at==limit){
        if(m->b.score<=heap[0].score)return;
        std::pop_heap(heap.begin(),heap.end());
        at=heap.back().index;
        heap.pop_back();
    }
    array[at].m=*m;
    for(int j=0;j<H;j++)memcpy(array[at].cells+128*j,p+16*L*j,128);
    heap.push_back({m->b.score,at});
    std::push_heap(heap.begin(),heap.end());
}
extern "C" int extract(const byte *image,int w,int h,const s8 *weights,Window *dest,int cap){
    static_assert(sizeof(Window)==2096);
    limit=cap; array=dest; heap.clear();
    pyramid(image,w,h,weights);
    return heap.size();
}
