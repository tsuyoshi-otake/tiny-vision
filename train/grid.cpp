#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>
using namespace std;
static inline int rnd(double x,int w){return max(0,min(w-1,(int)floor(x+.5)));}
extern "C" int extract(uint8_t *data,int w,int h,double *ss,int nl,uint8_t *out){
 int M=w+1;
 vector<float> integral((h+1)*M);
 for(int y=0;y<h;y++){
   float r=0;
   for(int x=0;x<w;x++){
      uint8_t *b=data+3*(y*w+x);
      r+=(b[0]+b[1]*2+b[2])*.25f;
      integral[(y+1)*M+x+1]=r+integral[y*M+x+1];
   }
 }
 for(int l=0;l<nl;l++){
    const double s=ss[l];
    int U=ceil(w/s)+6,V=ceil(h/s)+4,W=U*5,H=V*5;
    vector<uint8_t> z(U*V*8);
    vector<float> g(W*H),a(U*V*8),norm(U*V),blk(U*V);
    vector<int> X(W+1);
    for(int x=0;x<=W;x++)X[x]=rnd((x/5.-3)*s,w);
    for(int y=0;y<H;y++){
       int lo=rnd((y/5.-2)*s,h),hi=max(lo+1,rnd(((y+1)/5.-2)*s,h));
       auto b=integral.data()+lo*M,e=integral.data()+hi*M;
       for(int x=0;x<W;x++){
          int u=X[x],v=max(u+1,X[x+1]);
          g[y*W+x]=(double(e[v])-e[u]-b[v]+b[u])/((v-u)*(hi-lo));
       }
    }
    for(int y=2;y<H-3;y++)for(int x=2;x<W-3;x++){
       int k=y*W+x;
       double dx=double(g[k+1])-g[k-1],dy=double(g[k+W])-g[k-W],l=sqrt(dx*dx+dy*dy);
       if(l<1)continue;
       double ang=atan2(dy,dx)*(8/M_PI)+8;
       int b=int(ang),j0=b&7,j1=(b+1)&7;
       double t=ang-b;
       double col=(x-2)/5.,row=(y-2)/5.;
       int xx=int(col),yy=int(row);
       double fx=col-xx,fy=row-yy;
       for(int m=0;m<2;m++)for(int n=0;n<2;n++){
         int e=((yy+m)*U+xx+n)*8;
         double c=l*(n?fx:1-fx)*(m?fy:1-fy);
         a[e+j0]+=c*(1-t);a[e+j1]+=c*t;
       }
    }
    for(int i=0;i<U*V*8;i++)norm[i>>3]+=double(a[i])*a[i];
    for(int y=0;y<V-1;y++)for(int x=0;x<U-1;x++){
       int i=y*U+x;
       blk[i]=1/sqrt(2000.+norm[i]+norm[i+1]+norm[i+U]+norm[i+U+1]);
    }
    for(int i=U+1;i<U*(V-1)-1;i++)for(int k=i*8;k<i*8+8;k++){
       double u=a[k];
       z[k]=floor(.5+127*(min(.25,u*blk[i])+min(.25,u*blk[i-1])+min(.25,u*blk[i-U])+min(.25,u*blk[i-U-1])));
    }

    auto clip=[](double f)->uint8_t{return rnd(f,256);};
    for(int y=0,i=0;y<V;y++)for(int x=0;x<U;x++,i++){
      for(int j=0;j<8;j++)out[j]=z[i*8+j];
      out[8]=clip(34*log1p(sqrt(double(norm[i]))/8));
      const double px=(x-2.5)*s,py=(y-1.5)*s;
      double val=0;
      int t=y*5*W+x*5+2*W+2;
      for(int j=-1;j<=1;j++)for(int a=-1;a<=1;a++)val+=g[t+W*j*2+a*2];
      out[9]=clip(val/9);
      uint8_t *p=data+3*(rnd(py,h)*w+rnd(px,w));
      out[10]=clip(128+(p[0]-p[2])*1.4);
      out[11]=clip(128+(2*p[1]-p[0]-p[2])*1.2);
      out[12]=clip(175+52*log2(12*s/h));
      out[13]=clip(64+128*py/h);
      out[14]=clip(350*abs(px/w-.5));
      out+=15;
    }
 }
 return 0;
}
