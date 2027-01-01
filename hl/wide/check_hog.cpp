// Offline only. From this directory run
// g++ -O3 -mavx2 -fno-strict-aliasing check_hog.cpp -o /tmp/check_hog
// /tmp/check_hog                              (deterministic synthetic stress test)
// /tmp/check_hog --rgba < development.bin    (width, height as LE32 + RGBA bytes)
// Times are CPU microseconds per frame for channels() alone. The streaming
// mode uses the round2 deployment schedule, independent of the trained weights.
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <initializer_list>

namespace reference {
#include "../round2/hog.h"
}
#undef LOCAL
namespace optimized {
#include "hog.h"
}
#undef LOCAL

static unsigned char frame[640*640*4];
static signed char weights[reference::D];
static long long elapsed[2];
static int frames, levels;
static long long ticks(){
    timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
static void check(bool ok,const char *location,int pitch){
    if(!ok){
        std::fprintf(stderr,"Mismatch at frame %d, pitch %d, %s\n",frames,pitch,location);
        std::exit(1);
    }
}
static void level(int width,int height,int pitch){
    int nx=(width<<8)/(5*pitch),ny=(height<<8)/(5*pitch);
    if(nx<1||ny<1)return;
    // Alternate the execution order so neither version always reads a warm image.
    for(int j=0;j<2;j++){
        int which=(levels+j)&1;
        long long start=ticks();
        if(which)optimized::channels(pitch,nx,ny,frame,width);
        else reference::channels(pitch,nx,ny,frame,width);
        elapsed[which]+=ticks()-start;
    }
    for(int y=0;y<5*ny;y++){
        int i=y*reference::R;
        check(!std::memcmp(reference::gray+i,optimized::gray+i,5*nx),"luma",pitch);
    }
    for(int y=0;y<=ny;y++){
        int i=(y+1)*reference::L+1;
        check(!std::memcmp(reference::hist+i,optimized::hist+i,(nx+1)*sizeof(reference::Hist)),"histogram",pitch);
    }
    for(int y=0;y<ny+16;y++){
        int i=y*reference::L*16;
        check(!std::memcmp(reference::feat+i,optimized::feat+i,(nx+16)*16),"features or padding",pitch);
    }
    for(int cy=5;cy<=ny-5;cy++)for(int cx=2;cx<=nx-2;cx++){
        int i=(cy*reference::L+cx+4)*16;
        int rows=1+(cx+cy+levels)%16;
        check(reference::dot(reference::feat+i,weights,rows)==
              optimized::dot(optimized::feat+i,weights,rows),"dot",pitch);
    }
    ++levels;
}

static void test(int width,int height,bool stress){
    for(int y=1;y<=height;y++){
        int sum=0;
        for(int x=1;x<=width;x++){
            const auto *p=frame+((y-1)*width+x-1)*4;
            sum+=(p[0]+2*p[1]+p[2])>>2;
            int i=y*reference::S+x;
            optimized::sat[i]=reference::sat[i]=reference::sat[i-reference::S]+sum;
        }
    }
    if(stress){
        for(int p:{145,146,166,215,255,256,257,300,511,512,513,997,2047,3276,4096,4097})
            level(width,height,p);
    }else{
        for(int p=166;(height<<8)/(5*p)>=10&&(width<<8)/(5*p)>=4;
            p=p==166?215:p==215?255:(p*292+128)>>8)level(width,height,p);
    }
    ++frames;
}
int main(int argc,char **argv){
    unsigned state=1;
    auto next=[&](){state=1664525*state+1013904223;return state>>24;};
    for(auto &x:weights)x=static_cast<signed char>(next());
    if(argc==2&&std::strcmp(argv[1],"--rgba")==0){
        for(;;){
            std::uint32_t size[2];
            size_t got=std::fread(size,1,sizeof(size),stdin);
            if(!got&&std::feof(stdin))break;
            if(got!=sizeof(size)||size[0]-1>=640||size[1]-1>=640)return 2;
            size_t pixels=size[0]*size[1];
            if(std::fread(frame,4,pixels,stdin)!=pixels)return 2;
            test(size[0],size[1],false);
        }
    }else if(argc==1){
        for(int k=0;k<10;k++){
            int w=k<4?640:(k==4?19:300+int(next()));
            int h=k<4?640:(k==4?31:300+int(next()));
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)for(int i=0;i<4;i++)
                frame[(y*w+x)*4+i]=k==0?255:k==1?(x&2?255:0):
                    k==2?((x^y)&2?255:0):next();
            test(w,h,true);
        }
    }else return 2;
    if(!frames||!levels)return 2;
    std::printf("%d frames, %d levels identical. channels CPU us/frame, round2 %lld, wide %lld\n",
                frames,levels,elapsed[0]/1000/frames,elapsed[1]/1000/frames);
}
