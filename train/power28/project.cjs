// B4 is 16 channels per cell. The three kernel rows are two feature rows
// apart. Each row of weights contains ten filters followed by their mirrors.
'use strict'
const silu=x=>x/(1+Math.exp(-x))
function conv(a,idx,width,k,b,out){
 // Keep the accumulators local and round only after activation.
 let l0=b[0],l1=b[1],l2=b[2],l3=b[3],l4=b[4],l5=b[5],l6=b[6],l7=b[7],l8=b[8],l9=b[9]
 let r0=l0,r1=l1,r2=l2,r3=l3,r4=l4,r5=l5,r6=l6,r7=l7,r8=l8,r9=l9
 for(let row=0,t=0;row<3;row++){
  const start=idx+row*width*32
  for(let i=start;i<start+16;i++,t+=20){
   const x=a[i]
   l0+=k[t]*x;l1+=k[t+1]*x;l2+=k[t+2]*x;l3+=k[t+3]*x;l4+=k[t+4]*x
   l5+=k[t+5]*x;l6+=k[t+6]*x;l7+=k[t+7]*x;l8+=k[t+8]*x;l9+=k[t+9]*x
   r0+=k[t+10]*x;r1+=k[t+11]*x;r2+=k[t+12]*x;r3+=k[t+13]*x;r4+=k[t+14]*x
   r5+=k[t+15]*x;r6+=k[t+16]*x;r7+=k[t+17]*x;r8+=k[t+18]*x;r9+=k[t+19]*x
  }
 }
 out[0]=silu(l0);out[1]=silu(l1);out[2]=silu(l2);out[3]=silu(l3);out[4]=silu(l4)
 out[5]=silu(l5);out[6]=silu(l6);out[7]=silu(l7);out[8]=silu(l8);out[9]=silu(l9)
 out[10]=silu(r0);out[11]=silu(r1);out[12]=silu(r2);out[13]=silu(r3);out[14]=silu(r4)
 out[15]=silu(r5);out[16]=silu(r6);out[17]=silu(r7);out[18]=silu(r8);out[19]=silu(r9)
}

function project({kernel,bias,head,offset},a,b,W,H,s){
 const limit=Math.min(60,W*H),top=new Int32Array(limit),scores=new Float32Array(limit)
 // Reuse the evicted feature vector so box regression never repeats a convolution.
 const kept=Array.from({length:limit},()=>new Float32Array(20))
 let r=new Float32Array(20),count=0
 for(let i=0,j=0;i<W*H;i++,j+=16){
  conv(a,j,W,kernel,bias,r)
  let z=offset[0]
  for(let t=0;t<8;t++)z+=head[t]*(b[j+t]+b[j+t+8])
  for(let t=0;t<10;t++)z+=head[t+8]*(r[t]+r[t+10])
  z=Math.fround(z)
  if(count===limit&&z<=scores[limit-1])continue
  let k=Math.min(limit-1,count)
  const next=kept[k]
  while(k&&z>scores[k-1]){
   scores[k]=scores[k-1];top[k]=top[k-1];kept[k]=kept[k-1];k--
  }
  scores[k]=z;top[k]=i;kept[k]=r;r=next
  if(count<limit)count++
 }
 const out=[]
 for(let i=0;i<count;i++){
  const k=top[i],j=k*16,r=kept[i]
  const v=offset.slice(),f=new Float32Array(12)
  for(let t=0;t<18;t++){
   const left=t<8?b[j+t]:r[t-8],right=t<8?b[j+t+8]:r[t+2]
   const sum=left+right,dif=left-right
   if(t<8)f[t]=sum*.5
   if(t<4)f[8+t]=Math.abs(dif)*.5
   v[1]+=head[18+t]*dif
   v[2]+=head[36+t]*sum
   v[3]+=head[54+t]*sum
   v[4]+=head[72+t]*sum
  }
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,v[4]))/4)
  const w=h*.5*Math.exp(Math.max(-2.5,Math.min(2.5,v[3]))/2.25)
  out.push({x:s*(k%W+1.5+v[1])-w/2,y:s*(Math.floor(k/W)+5.5+1.5*v[2])-h/2,
    w,h,s,score:scores[i],f})
 }
 return out
}
module.exports={conv,project}
