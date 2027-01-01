// Offline integer logistic boosting. Thresholds and topology are selected anew
// for every node. No floating-point loss or pretrained teacher is used.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <numeric>
#include "patches.cpp"
#include "rules.h"
using namespace std;
using i64=int64_t;
constexpr int B=32;
struct Split {i64 gain; int feature,cut;};
struct Bin {int g,h;};
static inline int prob(int value){
    int t=1024;
    for(int i=0;i<min(128,abs(value));i++)t=(t*1090+512)>>10;
    int q=1048576/(1024+t);
    return value<0?q:1024-q;
}
static inline i64 quality(i64 g,i64 h,int reg){return g*g/(h+reg);}
static int bin(int x){return clamp((x+64)>>2,0,B-1);}
static inline int splitval(int b){return (b+1)*4-65;}

extern "C" void learn(Window *windows,int *index,int *y,int n,int *seeds,int f,int nt,
                      int step,int reg,int gain,int ntry,unsigned seed,Tree *trees){
    int lut[257];
    for(int i=-128;i<=128;i++)lut[i+128]=prob(i);
    vector<unsigned char> values((size_t)n*f);
    vector<int> scores(n),part(n);
    vector<Bin> grad(n);
    vector<std::array<int,12>> attrs(n);
    for(int i=0;i<n;i++){
        const Window &q=windows[index[i]];
        attributes(&q.m,attrs[i].data());
        scores[i]=((q.m.b.score-240000)*gain)>>10;
    }
    // Transpose in blocks so the histogram pass is sequential.
    #pragma omp parallel for schedule(static)
    for(int block=0;block<n;block+=64){
        for(int k=0;k<f;k++){
            for(int i=block;i<min(n,block+64);i++)
                values[(size_t)k*n+i]=bin(test_value(seeds[k],attrs[i].data(),windows[index[i]].cells,128));
        }
    }
    for(int t=0;t<nt;t++){
        Tree &tree=trees[t];

        for(int i=0;i<n;i++){
            int p=lut[128+clamp(scores[i],-128,128)];
            int g=1024*y[i]-p,h=max(1,(p*(1024-p))>>10);
            grad[i]={g,h};
            part[i]=0;
        }
        // Candidate subset without replacement. Always include the part tests.
        vector<int> order(f);
        iota(order.begin(),order.end(),0);
        int use=min(f,ntry);
        for(int i=12;i<use;i++){
            seed=seed*1664525u+1013904223u;
            swap(order[i],order[i+seed%(f-i)]);
        }
        for(int depth=0;depth<2;depth++){
            Bin sum[2]={};
            for(int i=0;i<n;i++){
                auto &v=sum[part[i]];
                v.g+=grad[i].g;v.h+=grad[i].h;
            }
            vector<std::array<Split,2>> best(use);
            #pragma omp parallel for schedule(static)
            for(int k=0;k<use;k++){
                Bin hist[2*B]={};
                const unsigned char *x=values.data()+(size_t)order[k]*n;
                for(int i=0;i<n;i++){
                    auto &b=hist[part[i]*B+x[i]];
                    b.g+=grad[i].g; b.h+=grad[i].h;
                }
                for(int side=0;side<(1<<depth);side++){
                    i64 g=0,h=0;
                    Split r={-1,0,0};
                    for(int j=0;j<B-1;j++){
                        auto b=hist[side*B+j];
                        g+=b.g;h+=b.h;
                        if(h<1000||sum[side].h-h<1000)continue;
                        i64 value=quality(g,h,reg)+quality(sum[side].g-g,sum[side].h-h,reg);
                        if(value>r.gain)r={value,order[k],j};
                    }
                    best[k][side]=r;
                }
            }
            Split r[2]={{-1,0,0},{-1,0,0}};
            for(auto const &a:best)for(int j=0;j<(1<<depth);j++)
                if(a[j].gain>r[j].gain)r[j]=a[j];
            for(int j=0;j<(1<<depth);j++){
                auto b=r[j];
                tree.node[depth+j]={(unsigned short)seeds[b.feature],(s8)splitval(b.cut)};
            }
            for(int i=0;i<n;i++){
                const Split &b=r[part[i]];
                part[i]=2*part[i]+(values[(size_t)b.feature*n+i]>b.cut);
            }
        }
        i64 g[4]={},h[4]={};
        for(int i=0;i<n;i++){g[part[i]]+=grad[i].g;h[part[i]]+=grad[i].h;}
        for(int j=0;j<4;j++){
            i64 a=step*abs(g[j]),b=h[j]+reg;
            int q=min<i64>(30,(a+b/2)/b);
            tree.value[j]=g[j]>0?q:-q;
        }
        for(int i=0;i<n;i++)scores[i]+=tree.value[part[i]];
    }
}
extern "C" void predict(Window *windows,int n,Tree *trees,int nt,s8 *outrows){
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        int a[12];
        attributes(&windows[i].m,a);
        for(int j=0;j<nt;j++)outrows[(size_t)i*nt+j]=leaf(trees+j,a,windows[i].cells,128);
    }
}
