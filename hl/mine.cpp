// Offline only. All geometry here uses hundredths of a pixel for COCO labels.
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#define TRAIN
#include "detect.c"
using std::vector; using std::min; using std::max; using std::swap; using std::clamp; using std::fill;
struct Sample { int value; byte row[D]; };
struct Task {
    int n,all,mode,bw,bh,rows;
    const Box *truth;
    const s8 *weight;
    vector<Sample> samples;
    vector<Box> best;
    uint32_t seed;
    int floor;
    uint32_t next(){ seed=1664525*seed+1013904223u; return seed; }
};
static thread_local Task job;
static void copy(byte *dst,const byte *p,int rows){
    for(int i=0;i<rows;i++)memcpy(dst+128*i,p+L*16*i,128);
}
static inline const byte *window(int cx,int cy,int rows){
    return feat+((cy+PAD-rows/2)*L+cx+PAD-W/2)*16;
}
static int overlap(Box b,const Box *truth,int n){
    for(int i=0;i<n;i++){
        Box g=truth[i];
        int w=min(100*(b.x+b.w),g.x+g.w)-max(100*b.x,g.x);
        int h=min(100*(b.y+b.h),g.y+g.h)-max(100*b.y,g.y);
        if(w>0 && h>0 && 5LL*w*h >= 10000LL*b.w*b.h + 1LL*g.w*g.h) return 1;
    }
    return 0;
}
static void sweep(int nx,int ny,int step,int width,int height){
    Task &t=job;
    int bh=t.bh, bw=t.bw, rows=t.rows, y0=bh/2-1;
    if(t.mode!=2){
        for(int i=0;i<t.n;i++){
            Box g=t.truth[i];
            if(g.w*100<g.h*20 || g.w*100>g.h*59)continue;
            // Nearest grid positions on the most appropriate scales.
            int dh=(int)(256LL*g.h/(step*100))-bh;
            if(abs(dh)>2)continue;
            int gx=(2*g.x+g.w)*128/step,gy=(2*g.y+g.h)*128/step;
            for(int cx=gx/100;cx<=gx/100+1;cx++)for(int cy=gy/100;cy<=gy/100+1;cy++){
                if(cx<2||cx>nx-2||cy<y0||cy>ny-y0)continue;
                int dx=gx-100*cx,dy=gy-100*cy;
                int err=(int)(256LL*g.h/step)-bh*100;
                int loss=4*dx*dx+dy*dy+err*err/3;
                if(loss>25000||abs(dx)>90)continue;
                int val=50000-loss;
                if(t.mode)val=30000000+dot(window(cx,cy,rows),t.weight,rows)-loss/3;

                int at=i*2;
                if(val>t.samples[at].value)t.samples[at+1]=t.samples[at];
                else at++;
                if(val>t.samples[at].value){
                    t.samples[at].value=val;
                    copy(t.samples[at].row,window(cx,cy,rows),rows);
                }
            }
        }
    }
    for(int cy=y0;cy<=ny-y0;cy++) for(int cx=2;cx<=nx-2;cx++){
        auto p=window(cx,cy,rows);
        if(t.mode==2){
            int s=dot(p,t.weight,rows);
            if(s<t.floor)continue;
            Box b=box(cx,cy,step,bw,bh,width,height);b.score=s;
            t.best.push_back(b);
            continue;
        }
        int bin=cy*6/ny*6+cx*6/nx;
        int at=2*t.n+bin;
        int s=t.mode==0?int(t.next()>>2):dot(p,t.weight,rows);
        // During hard-negative mining, compete with larger false alarms too.
        if(t.mode)s+=step*5;
        if(s<=t.samples[at].value)continue;
        Box b=box(cx,cy,step,bw,bh,width,height);
        if(overlap(b,t.truth,t.all))continue;
        t.samples[at].value=s;
        copy(t.samples[at].row,p,rows);
    }
}
extern "C" int extract(const byte *rgba,int width,int height,const Box *truth,int n,int all,
    int mode,int bw,int bh,int rows,const s8 *weight,byte *dest,int arg,int seed){
    auto &t=job;
    t.truth=truth;t.n=n;t.all=all;t.mode=mode;t.bw=bw;t.bh=bh;t.rows=rows;
    t.weight=weight;t.seed=seed;t.floor=arg;
    t.best.clear();t.samples.resize(2*n+36);
    for(int i=0;i<2*n+36;i++)t.samples[i].value=i<2*n ? 0 : -100000000;
    pyramid(rgba,width,height);
    if(mode==2){
        sort(t.best.begin(),t.best.end(),[](Box a,Box b){return a.score>b.score;});
        int take=min(4096,(int)t.best.size());
        if(take)memcpy(dest,t.best.data(),take*sizeof(Box));
        return take;
    }
    int d=rows*128, total=0, positives=0;
    auto append=[&](int i){
        memcpy(dest+total*d,t.samples[i].row,d);total++;
    };
    for(int i=0;i<2*n;i++)if(t.samples[i].value>0)append(i);
    positives=total;
    sort(t.samples.begin()+2*n,t.samples.end(),[](const Sample &a,const Sample &b){return a.value>b.value;});
    for(int i=0;i<arg;i++)if(t.samples[2*n+i].value>-100000000)append(2*n+i);
    return (positives<<16)+total;
}
// Soft-margin linear SVM, dual coordinate ascent with fixed-point coefficients.
// A virtual constant feature regularizes the intercept. Reflect examples on the fly.
extern "C" void fit(byte *X,int *label,int n,int rows,int rounds,int cost,int ratio,int *w){
    int d=rows*128;
    constexpr int offset=512;
    constexpr int64_t margin=1LL<<32;
    fill(w,w+d+1,0);
    vector<int> alpha(2*n),indices(2*n),norm(n);
    vector<byte> flip(d);
    for(int i=0;i<n;i++){
        auto x=X+(size_t)i*d;
        int v=offset*offset;
        for(int k=0;k<d;k++)v+=x[k]*x[k];
        norm[i]=v;
    }
    for(int i=0;i<2*n;i++)indices[i]=i;
    uint32_t seed=8421;
    for(int epoch=0;epoch<rounds;epoch++){
        for(int i=2*n-1;i>0;i--){
            seed=seed*1664525u+1013904223u;
            swap(indices[i],indices[seed%(i+1)]);
        }
        for(int j:indices){
            int i=j/2;
            byte *p=X+(size_t)i*d;
            if(j&1){
                for(int k=0;k<d;k++)flip[k]=p[(k&8)?(k^112):(((k^112)&~7)|((-k)&7))];
                p=flip.data();
            }
            int64_t score=int64_t(w[d])*offset;
            for(int k=0;k<d;k++) score+=int64_t(w[k])*p[k];
            int y=label[i];
            int reg=cost*(y>0?1:ratio);
            int64_t grad=margin-y*score-int64_t(reg)*alpha[j];
            int delta=(int)((grad+(grad>0?(norm[i]+reg)/2:-(norm[i]+reg)/2))/(norm[i]+reg));
            delta=clamp(delta,-alpha[j],200000-alpha[j]);
            if(!delta)continue;
            alpha[j]+=delta;
            delta*=y;
            for(int k=0;k<d;k++)w[k]+=delta*p[k];
            w[d]+=delta*offset;
        }
    }
}
