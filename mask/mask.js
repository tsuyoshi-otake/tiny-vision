// Spatial prior and pixel classifier packed into 66 independently chosen byte seeds.
class HumanMask {
  constructor(bytes){
    if(bytes.length!==66&&bytes.length!==496)throw Error('Expected 496 or 66 mask bytes')
    const a=[]
    for(let j=0;j<66;j++)for(let k=11;k<(j<32?14:13);k++)
      a.push(Number(BigInt.asIntN(64,BigInt(bytes[j])**BigInt(k))>>57n))
    this.W=a.slice(96)
    if(bytes.length===496){
      const expand=z=>[11,12].map(k=>Number(BigInt.asIntN(64,BigInt(z)**BigInt(k))>>57n))
      const units=Array.from(bytes.slice(66,474),expand).flat()
      this.hidden=Float32Array.from(units,(v,i)=>v/bytes[474+Math.floor(i/68)])
      const scale=new DataView(bytes.buffer,bytes.byteOffset).getFloat32(492,true)
      this.out=Float32Array.from(Array.from(bytes.slice(486,492),expand).flat(),v=>v*scale)
    }
    this.P=Float32Array.from({length:2048},(_,i)=>{
      const x=Math.max(0,Math.min(5,(Math.min(i%32,31-i%32)+.5)*6/16-.5))
      const y=Math.max(0,Math.min(15,((i>>5)+.5)/4-.5))
      const u=x|0,v=y|0,dx=x-u,dy=y-v
      const row=j=>a[j*6+u]*(1-dx)+a[j*6+Math.min(u+1,5)]*dx
      return (row(v)*(1-dy)+row(Math.min(15,v+1))*dy)/14
    })
  }
  features(p) {
    const n=2048,X=new Float32Array(n*68),P=this.P
    const diff=(i,j)=>Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2])
    const L=new Float32Array(n),U=new Float32Array(n)
    for(let i=0;i<n;i++){
      const x=i%32,y=i>>5,z=i*68,r=p[i*4],g=p[i*4+1],b=p[i*4+2]
      const gray=(r+g+b)/765,sat=(Math.max(r,g,b)-Math.min(r,g,b))/128
      const l=L[i]=x?diff(i,i-1):0,u=U[i]=y?diff(i,i-32):0
      X[z]=1;X[z+1]=P[i];X[z+2]=Math.abs(x-15.5)/16;X[z+3]=y/64
      X[z+4]=gray;X[z+5]=sat;X[z+6]=(r-g)/100;X[z+7]=(b-g)/100
      X[z+8]=gray*P[i];X[z+9]=sat*P[i];X[z+10]=l/300;X[z+11]=u/300
      X[z+12]=l*P[i]/300;X[z+13]=u*P[i]/300;X[z+14]=+(y<12);X[z+15]=+(y>=40)
    }
    // Horizontal intervening contours, similar-color references and boundary evidence.
    for(let y=0;y<64;y++)for(let step of [1,-1]){
      const from=32*y+(step<0?31:0)
      let hi=0,total=0
      for(let k=0;k<32;k++){
        const j=from+k*step,z=j*68+16+(k<16?0:6),d=k?diff(j,j-step):0
        hi=Math.max(hi,d);total+=d
        let ds=1000
        for(let s=0;s<4;s++)ds=Math.min(ds,diff(j,from+step*s))
        X[z]=hi/300;X[z+1]=total/600;X[z+2]=ds/300
        X[z+3]=Math.exp(-ds/50);X[z+4]=Math.exp(-hi/90)
        X[z+5]=P[j]*Math.exp(-ds/60)
      }
      hi=total=0
      for(let k=15;k>=0;k--){
        let j=from+k*step,z=j*68+28,d=k<15?diff(j,j+step):0
        hi=Math.max(hi,d);total+=d
        let ds=1000
        for(let s=12;s<20;s++)ds=Math.min(ds,diff(j,from+step*s))
        X[z]=hi/300;X[z+1]=total/600;X[z+2]=ds/300;X[z+3]=Math.exp(-ds/50)
      }
    }
    // Raster-sweep geodesics. High image gradients make paths expensive.
    for(let k=0;k<4;k++){
      const A=new Float32Array(n),B=new Float32Array(n)
      const smooth=k%2===0
      for(let i=0;i<n;i++){
        const x=Math.abs(i%32-15.5)
        A[i]=(k<2?x>13:P[i]<-1.5)?0:1e5
        B[i]=(k<2?x<3:P[i]>1.5)?0:1e5
      }
      for(let t=0;t<4;t++){
        const d=t%2===0?1:-1
        for(let i=d>0?0:n-1;i>=0&&i<n;i+=d){
          if((d>0?i%32:31-i%32)>0){
            const j=i-d,v=L[d>0?i:j],w=smooth?v+2:Math.min(128,(v*v)/90+1)
            A[i]=Math.min(A[i],A[j]+w);B[i]=Math.min(B[i],B[j]+w)
          }
          const j=i-32*d
          if(j>=0&&j<n){
            const v=U[d>0?i:j],w=smooth?v+2:Math.min(128,(v*v)/90+1)
            A[i]=Math.min(A[i],A[j]+w);B[i]=Math.min(B[i],B[j]+w)
          }
        }
      }
      for(let i=0;i<n;i++){
        const z=i*68+32+k*4
        X[z]=Math.log1p(A[i]/80);X[z+1]=Math.log1p(B[i]/80)
        X[z+2]=(A[i]-B[i])/(A[i]+B[i]+30)
        X[z+3]=Math.exp(-A[i]/120)-Math.exp(-B[i]/120)
      }
    }
    // Sample foreground and background colors from the learned prior.
    const key=new Int32Array(n)
    for(let k=0;k<5;k++){
      const shift=[6,5,4,5,4][k],local=k>2,size=1<<(8-shift)
      const bins=size**3,F=new Float32Array(bins*(local?4:1)),G=new Float32Array(F.length)
      for(let i=0;i<n;i++){
        const j=key[i]=((p[4*i]>>shift)*size+(p[4*i+1]>>shift))*size+(p[4*i+2]>>shift)+(local?(i>>9)*bins:0)
        if(P[i]>0)F[j]+=Math.min(1,P[i]/2);else G[j]+=Math.min(1,-P[i]/2)
      }
      for(let i=0;i<n;i++){
        const z=i*68+48+k*4,j=key[i],a=F[j],b=G[j]
        X[z]=Math.log1p(a);X[z+1]=Math.log1p(b)
        X[z+2]=(a-b)/(a+b+3);X[z+3]=(a-b)/(a+b+3)*P[i]
      }
    }
    return X
  }
  predict(rgba,w,h,box){
    const p=new Uint8Array(8192),n=2048
    for(let i=0;i<n;i++){
      const x=Math.max(0,Math.min(w-1,Math.floor(box.x+(i%32+.5)*box.w/32)))
      const y=Math.max(0,Math.min(h-1,Math.floor(box.y+((i>>5)+.5)*box.h/64)))
      const j=(y*w+x)*4
      p[i*4]=rgba[j];p[i*4+1]=rgba[j+1];p[i*4+2]=rgba[j+2]
    }
    const X=this.features(p),A=new Float32Array(n),result=new Uint8Array(n)
    for(let i=0;i<n;i++){
      let s=0;for(let j=0;j<68;j++)s+=this.W[j]*X[i*68+j]
      if(this.hidden)for(let k=0;k<12;k++){
        let t=0
        for(let j=0;j<68;j++)t+=this.hidden[k*68+j]*X[i*68+j]
        s+=this.out[k]*Math.tanh(t)
      }
      A[i]=s
    }
    // Two color-aware message passes favor neighboring pixels across weak edges.
    let r=A.slice(),b=new Float32Array(n)
    for(let t=0;t<2;t++){
      for(let i=0;i<n;i++){
        let v=0,m=0
        const x=i%32,y=i>>5
        for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
          if(!dy&&!dx||y+dy<0||y+dy>63||x+dx<0||x+dx>31)continue
          const j=i+dy*32+dx
          const e=Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2])
          const w=1/(1+(e/65)**2)/(dy*dy+dx*dx)
          v+=w*r[j]/(40+Math.abs(r[j]))
          m+=w
        }
        b[i]=A[i]+190*v/(m+2)
      }
      const tmp=r;r=b;b=tmp
    }
    for(let i=0;i<n;i++)result[i]=+(r[i]>-20)
    return result
  }
}
