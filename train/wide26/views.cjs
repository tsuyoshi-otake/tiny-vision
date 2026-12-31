// Supplemental views for the photo-only experiment. All adaptive settings,
// including the transform table, are present in the packed model.
'use strict'
const {Model,original}=require('./trace.cjs')
const {batch}=require('./batch.cjs')
// width %, height %, reflected border % (on each side), minimum height, flip
const defaults=[100,100,0,32,0, 62,100,8,48,0, 84,133,5,64,1, 150,150,0,64,1]
function coords(size,pad,n,flip){
 const offset=new Int32Array(n+pad*2),next=new Int32Array(n+pad*2)
 const frac=new Float64Array(n+pad*2)
 const mirror=i=>{const j=((i%(2*size))+2*size)%(2*size);return j<size?j:2*size-1-j}
 for(let k=0;k<offset.length;k++){
  const x=((flip?n-1-(k-pad):k-pad)+.5)*size/n-.5,i=Math.floor(x)
  offset[k]=mirror(i);next[k]=mirror(i+1);frac[k]=x-i
 }
 return [offset,next,frac]
}
function transform(p,w,h,sx,sy,border,flip){
 const reduction=Math.max(1,Math.sqrt(w*h*(sx/100)*(sy/100)*(1+border/50)**2/1190000))
 const u=Math.max(1,Math.round(w*sx/100/reduction)),v=Math.max(1,Math.round(h*sy/100/reduction))
 const dx=Math.round(u*border/100),dy=Math.round(v*border/100),W=u+dx*2,H=v+dy*2
 const [left,right,fx]=coords(w,dx,u,flip),[up,down,fy]=coords(h,dy,v,false)
 const data=new Uint8Array(4*W*H)
 for(let y=0,k=0;y<H;y++)for(let x=0;x<W;x++,k+=4){
  const i=4*(up[y]*w+left[x]),j=4*(up[y]*w+right[x]),t=4*(down[y]-up[y])*w
  const a=fx[x],b=fy[y]
  for(let c=0;c<3;c++)data[k+c]=Math.round((1-b)*((1-a)*p[i+c]+a*p[j+c])+b*((1-a)*p[i+t+c]+a*p[j+t+c]))
  data[k+3]=255
 }
 function restore(box){
  const x=((flip?W-box.x-box.w:box.x)-dx)*w/u,y=(box.y-dy)*h/v
  const X=Math.max(x,0),Y=Math.max(y,0)
  return {x:X,y:Y,w:Math.min(w,x+box.w*w/u)-X,h:Math.min(h,y+box.h*h/v)-Y,score:box.score,label:'person'}
 }
 return {data,W,H,restore}
}
function more(model,p,w,h,table){
 const views=[]
 for(let i=0;i<table.length;i+=5){
  const [sx,sy,border,minHeight,flip]=table.slice(i,i+5),opt={minHeight,threshold:-10}
  if(sx===100&&sy===100&&!border&&!flip)views.push(model.run(p,w,h,opt))
  else{
   const {data,W,H,restore}=transform(p,w,h,sx,sy,border,flip)
   const found=model.run(data,W,H,opt)
   views.push(found.map(restore).filter(b=>b.w>0&&b.h>0))
  }
 }
 return views
}
function make(){
 const net=new Model(original)
 return (row,p)=>JSON.stringify({id:row.id,table:defaults,views:more(net,p,row.width,row.height,defaults)})
}
module.exports={more,defaults,transform}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
