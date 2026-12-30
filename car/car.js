// Side-view cars, 12 x 4 HOG cells, shared left/right filters.
class CarDetector {
  constructor(bytes){
    const w=this.w=new Float32Array(768)
    for(let j=0;j<384;j++){
      const k=j%16,x=(j>>4)%6,y=j/96|0
      const a=BigInt(bytes[j>>1])**BigInt(14+(j&1))
      const v=Number(BigInt.asIntN(64,a)>>57n)
      w[y*192+x*16+k]=w[y*192+(11-x)*16+((8-k)&15)]=v
    }
    const b=new DataView(bytes.buffer,bytes.byteOffset)
    this.bias=b.getFloat32(192,true)
    this.scale=b.getFloat32(196,true)
  }
  // Normalized histograms over 8 x 8 cells on a 4px grid.
  static hog(g,W,H){
    const C=W>>2,R=H>>2, S=C*16
    const a=new Float32Array(S*R),f=new Float32Array(S*R)
    for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){
      const i=y*W+x,u=g[i+1]-g[i-1],v=g[i+W]-g[i-W]
      const m=Math.sqrt(u*u+v*v)
      if(m<1)continue
      const d=Math.atan2(v,u)*(8/Math.PI)+16,j=d|0,t=d-j,p=(y>>2)*S+(x>>2)*16
      a[p+(j&15)]+=m*(1-t)
      a[p+((j+1)&15)]+=m*t
    }
    for(let y=0;y<R-1;y++)for(let x=0;x<C-1;x++){
      const p=y*S+x*16
      let s=14400
      for(let j=p;j<p+16;j++){
        const z=f[j]=a[j]+a[j+16]+a[j+S]+a[j+S+16]
        s+=z*z
      }
      s=1/Math.sqrt(s)
      for(let j=p;j<p+16;j++)f[j]=Math.min(.55,f[j]*s)
    }
    return f
  }
  static sample(g,w,h,W,H,r,dx,dy){
    const t=new Float32Array(W*H)
    for(let y=0;y<H;y++){
      const Y=Math.min(h-1.001,Math.max(0,dy+y*r)),p=(Y|0)*w,v=Y-(Y|0)
      for(let x=0;x<W;x++){
        const X=Math.min(w-1.001,Math.max(0,dx+x*r)),j=p+(X|0),u=X-(X|0)
        t[y*W+x]=(g[j]*(1-u)+g[j+1]*u)*(1-v)+(g[j+w]*(1-u)+g[j+w+1]*u)*v
      }
    }
    return t
  }
  detect(image,width,height,threshold=0){
    const g=new Float32Array(width*height), candidates=[]
    for(let i=0;i<g.length;i++)g[i]=.299*image[4*i]+.587*image[4*i+1]+.114*image[4*i+2]
    for(let r=Math.max(.56,width/900);r*82<=width&&r*36<=height;r*=1.16){
      const W=4*Math.ceil(width/r/4)+32,H=4*Math.ceil(height/r/4)+8,S=4*W
      const f=CarDetector.hog(CarDetector.sample(g,width,height,W,H,r,-16*r,-4*r),W,H)
      for(let y=4;y+36<=H;y+=4)for(let x=0;x+96<=W;x+=4){
        let z=0,i=0
        for(let Y=y;Y<y+32;Y+=8)for(let X=x;X<x+96;X+=8){
          const start=Y*W+X*4
          for(let j=start;j<start+16;j++)z+=f[j]*this.w[i++]
        }
        const score=(z-this.bias)*this.scale
        if(score>=threshold)candidates.push({x:(x-18)*r,y:(y-8)*r,w:100*r,h:40*r,label:'car',score})
      }
    }
    const out=[]
    for(const d of candidates.sort((p,q)=>q.score-p.score)){
      const overlap=t=>{
        const w=Math.max(0,Math.min(d.x+d.w,t.x+t.w)-Math.max(d.x,t.x))
        const h=Math.max(0,Math.min(d.y+d.h,t.y+t.h)-Math.max(d.y,t.y))
        return w*h>.33*(d.w*d.h+t.w*t.h-w*h)
      }
      if(!out.some(overlap))out.push(d)
    }
    return out
  }
}
