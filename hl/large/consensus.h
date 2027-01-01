// Re-rank each proposed box using the agreement between adjacent positions
// and scales. Bounds are combined as edges to preserve positive width/height.
static inline Box consensus(Box a,const Box *raw,int n,int threshold,int bonus,int weight){
    int sum=0,x=0,y=0,right=0,bottom=0;
    for(int j=0;j<n && sum<12;j++){
        Box b=raw[j];
        if(b.score<a.score-75000)break;
        int w=lo(a.x+a.w,b.x+b.w)-hi(a.x,b.x);
        int h=lo(a.y+a.h,b.y+b.h)-hi(a.y,b.y);
        if(w<=0||h<=0||(100+threshold)*w*h<threshold*(a.w*a.h+b.w*b.h))continue;
        sum++;
        x+=b.x;y+=b.y;right+=b.x+b.w;bottom+=b.y+b.h;
    }
    if(sum>1){
        a.score+=bonus*(sum-1);
        if(weight){
            int d=sum*8;
            int v=sum*(8-weight);
            int l=(a.x*v+x*weight+d/2)/d;
            int t=(a.y*v+y*weight+d/2)/d;
            a.w=((a.x+a.w)*v+right*weight+d/2)/d-l;
            a.h=((a.y+a.h)*v+bottom*weight+d/2)/d-t;
            a.x=l;a.y=t;
        }
    }
    return a;
}
