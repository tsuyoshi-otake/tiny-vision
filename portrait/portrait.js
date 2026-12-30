// Aligned portrait benchmark only. This predicts a dataset annotation, not identity.
class Portrait {
  constructor(bytes) {
    const a = Uint8Array.from(bytes), [k, hi, lo, up] = a;
    if (![2,3,4].includes(k) || hi>1 || (a.length-4)*k!==(hi?288:192))
      throw Error("Invalid portrait model");
    this.n=hi?16:8;
    this.bias=(lo|up<<8)<<16>>16;
    this.w=[];
    for (const s of a.subarray(4)) for (let i=0;i<k;i++)
      this.w.push(Number(BigInt.asIntN(64,BigInt(s+33)**BigInt(14+i))>>57n));
  }
  predict(rgba,w,h) {
    if (!(w>0 && h>0 && rgba.length===4*w*h)) throw Error("Invalid RGBA");
    const maps=[this.n,8,8,8,8,8,8].map(n=>new Float64Array(n*n));
    const Y=new Float64Array(4096);
    const ix=Array.from({length:256},(_,i)=>Math.floor((2*i+1)*w/512));
    for (let y=0;y<64;y++) for (let x=0;x<64;x++) {
      let r=0,g=0,b=0;
      for (let t=y*4;t<y*4+4;t++){
        const row=Math.floor((2*t+1)*h/512)*w;
        for(let s=x*4;s<x*4+4;s++){
          const j=(row+ix[s])*4;
          r+=rgba[j];g+=rgba[j+1];b+=rgba[j+2];
        }
      }
      r/=16;g/=16;b/=16;
      const k=(y>>3)*8+(x>>3), z=64/this.n;
      const l=Y[y*64+x]=(r+g+b)/3;
      maps[0][Math.floor(y/z)*this.n+Math.floor(x/z)]+=l/(z*z);
      maps[1][k]+=(r-g)/64;
      maps[2][k]+=(b-g)/64;
      maps[3][k]+=(Math.max(r,g,b)-Math.min(r,g,b))/64;
    }
    for(let y=0;y<64;y++) for(let x=0;x<64;x++) {
      const i=y*64+x,k=(y>>3)*8+(x>>3);
      const dx=Math.abs(Y[x===63?i:i+1]-Y[x===0?i:i-1])/(x&&x<63?2:1);
      const dy=Math.abs(Y[y===63?i:i+64]-Y[y===0?i:i-64])/(y&&y<63?2:1);
      maps[4][k]+=Math.hypot(dx,dy)/64;
      maps[5][k]+=dx/64;
      maps[6][k]+=dy/64;
    }
    for(let i=0;i<64;i++) {
      maps[4][i]=Math.log1p(maps[4][i]);
      maps[5][i]=Math.log1p(maps[5][i])-Math.log1p(maps[6][i]);
    }
    let index=0,score=this.bias;
    for(let t=0;t<6;t++){
      const m=maps[t], n=t?8:this.n;
      const mean=m.reduce((a,b)=>a+b,0)/m.length;
      const scale=Math.sqrt(m.reduce((a,b)=>a+(b-mean)**2,0)/m.length)+(t>=4?.1:1);
      for(let y=0;y<n;y++) for(let x=0;x<n/2;x++){
        const v=(m[y*n+x]+m[y*n+n-1-x]-2*mean)*8/scale;
        score+=this.w[index++]*Math.floor(v+.500000001);
      }
    }
    return score;
  }
}
