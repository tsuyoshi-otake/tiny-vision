// Bounds are half-open. The learned shifts and the shape prior are mixed at 1/128.
static inline int clampi(int x,int lo,int hi){return x<lo?lo:x>hi?hi:x;}
static inline void adjust(int *x,int *y,int *w,int *h,int W,int H,const int *e,
                          int mix,int widen,int trim,int top){
    int l=clampi(*x+((*w*(e[0]*mix-8*widen)+512)>>10),0,W-1);
    int t=clampi(*y+((*h*(e[1]*mix+8*top)+512)>>10),0,H-1);
    int r=clampi(*x+*w+((*w*(e[2]*mix+8*widen)+512)>>10),l+1,W);
    int b=clampi(*y+*h+((*h*(e[3]*mix-8*trim)+512)>>10),t+1,H);
    *x=l;*y=t;*w=r-l;*h=b-t;
}
