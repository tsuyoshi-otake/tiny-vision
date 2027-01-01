// Development only. Score thousands of cascade, box and suppression policies.
// Values depend only on the cached windows, recorded per-tree votes and config.
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
struct Rect {int x,y,w,h;};
struct Meta {Rect r; int gate,raw,width,height,part[4];};
struct Config {
    int model,nt,gain,gate,early,reject,bias,small,nms,shape;
    int grow[4],trim[4];
};
struct Decision {int f1,cut,tp,fp,small,rejections,checked;};
struct Box {Rect r; int s;};
static int overlap(Rect a,Rect b){
    int x=max(0,min(a.x+a.w,b.x+b.w)-max(a.x,b.x));
    int y=max(0,min(a.y+a.h,b.y+b.h)-max(a.y,b.y));
    return x*y;
}
static int hit(Rect r,const Rect *gt,int n,bool *used){
    Rect a={r.x*100,r.y*100,r.w*100,r.h*100};
    int64_t numer=1,denom=2;
    int k=-1;
    for(int j=0;j<n;j++){
        if(used&&used[j])continue;
        Rect b=gt[j];
        int64_t w=min(a.x+a.w,b.x+b.w)-max(a.x,b.x);
        int64_t h=min(a.y+a.h,b.y+b.h)-max(a.y,b.y);
        if(w<=0||h<=0)continue;
        int64_t z=w*h,d=1LL*a.w*a.h+1LL*b.w*b.h-z;
        if((__int128)z*denom>=(__int128)d*numer){numer=z;denom=d;k=j;}
    }
    return k;
}
extern "C" void search(int nr,const Config *params,Decision *results,const Meta *meta,int N,
        const int *counts,int frames,const Rect *gt,const int *ng,const short *votes,
        const unsigned char *shape){
    #pragma omp parallel for schedule(dynamic,4)
    for(int t=0;t<nr;t++){
        auto c=params[t];
        int total=0,start=0,ntested=0,rejects=0;
        const Rect *truth=gt;
        const short *v=votes+(size_t)c.model*N*80;
        vector<pair<int,int>> detections;
        for(int i=0;i<frames;i++){
            auto n=ng[2*i],ignore=ng[2*i+1];
            vector<pair<int,int>> order;
            for(int j=start;j<start+counts[i];j++){
                auto &a=meta[j];
                if(a.gate<c.gate)break;
                auto b=v+80*j;
                ntested++;
                if(a.gate+1024*b[c.early-1]<c.reject){rejects++;continue;}
                int score=a.gate*c.gain+2048*b[c.nt-1]+c.bias*a.r.h+c.small*(a.r.h<75);
                order.push_back({-score,j});
            }
            int take=min(36,(int)order.size());
            partial_sort(order.begin(),order.begin()+take,order.end());
            Rect seen[36];bool used[256]={};int len=0;
            for(int z=0;z<take;z++){
                auto [s,j]=order[z];
                auto a=meta[j];Rect b=a.r;
                int k=shape[N*c.shape+j];
                int dx=b.w*c.grow[k]>>5;
                int right=min(a.width,b.x+b.w+dx);
                b.x=max(0,b.x-dx);
                b.w=right-b.x;
                b.h-=b.h*c.trim[k]>>5;
                int l=0;
                for(;l<len;l++){
                    Rect p=seen[l];
                    if((100+c.nms)*overlap(p,b)>=c.nms*(p.w*p.h+b.w*b.h))break;
                }
                if(l<len)continue;
                seen[len++]=b;
                int at=hit(b,truth,n,used);
                if(at>=0)used[at]=true;
                else if(hit(b,truth+n,ignore,nullptr)>=0)continue;
                detections.push_back({s,at<0?0:truth[at].h<7500?2:1});
            }
            total+=n;start+=counts[i];truth+=n+ignore;
        }
        sort(detections.begin(),detections.end());
        Decision best={};
        int tp=0,sm=0;
        for(int i=0;i<(int)detections.size();i++){
            tp+=detections[i].second>0;sm+=detections[i].second==2;
            if(i+1<(int)detections.size()&&detections[i].first==detections[i+1].first)continue;
            int f1=(int)(2000000LL*tp/(total+i+1));
            if(best.f1<f1)best={f1,-detections[i].first,tp,i+1-tp,sm,rejects,ntested};
        }
        results[t]=best;
    }
}
