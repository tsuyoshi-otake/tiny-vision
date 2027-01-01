#include "../wide/hog.h"
// Development-only. Include the exact integer matching used during policy search.
#define Box SearchBox
#include "policy.cpp"
#undef Box
#include "consensus.h"
struct Calib {int agree,bonus,weight,nms;};
struct Score {int f,cut,tp,fp;};
extern "C" void evaluate(int count,Calib *options,Score *results,int frames,
                         Box *boxes,int *counts,Rect *gt,int *ng){
    #pragma omp parallel for schedule(dynamic,2)
    for(int q=0;q<count;q++){
        auto c=options[q];
        auto raw=boxes;
        auto truth=gt;
        int total=0;
        vector<pair<int,int>> all;
        for(int i=0;i<frames;i++){
            int n=counts[i],people=ng[2*i],ignore=ng[2*i+1];
            Box b[256];
            for(int j=0;j<n;j++)b[j]=consensus(raw[j],raw,n,c.agree,c.bonus,c.weight);
            stable_sort(b,b+n,[](Box a,Box b){return a.score>b.score;});
            Rect seen[256];int used=0;
            bool taken[256]={};
            for(int j=0;j<n;j++){
                Rect r={b[j].x,b[j].y,b[j].w,b[j].h};
                int k=0;
                for(;k<used;k++){
                    auto other=seen[k];
                    if((100+c.nms)*overlap(r,other)>=c.nms*(r.w*r.h+other.w*other.h))break;
                }
                if(k<used)continue;
                seen[used++]=r;
                int t=hit(r,truth,people,taken);
                if(t>=0)taken[t]=true;
                else if(hit(r,truth+people,ignore,nullptr)>=0)continue;
                all.push_back({-b[j].score,t>=0});
            }
            raw+=n;truth+=people+ignore;total+=people;
        }
        sort(all.begin(),all.end());
        int tp=0;
        Score best={};
        for(int j=0;j<(int)all.size();j++){
            tp+=all[j].second;
            if(j+1<(int)all.size()&&all[j].first==all[j+1].first)continue;
            int f=2000000LL*tp/(total+j+1);
            if(f>best.f)best={f,-all[j].first,tp,j+1-tp};
        }
        results[q]=best;
    }
}
