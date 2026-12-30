// First seven signed coefficients, signed bias, divisor, penalties, then mask geometry.
// Pass the 32x64 sampled RGBA and final smoothed logits from HumanMask.predict.
function maskFeatures(p,r,params) {
 const [soft,head,core,side,waist,rows,step,distance,offset,smooth]=params.subarray(11)
 const grad=(i,j)=>(Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2]))/distance
 const gray=i=>(p[4*i]+p[4*i+1]+p[4*i+2])/765
 let gx=0,gy=0,dir=0,abs=0,upper=0,center=0,border=0,hips=0,corr=0,power=0
 for(let x=0;x<32;x++){
  let line=0
  const a=Math.abs(x-15.5)
  for(let y=0;y<64;y++){
   const i=32*y+x,dx=x?grad(i,i-1):0,dy=y?grad(i,i-32):0
   gx+=dx;gy+=dy
   if(x){
    const d=gray(i)-gray(i-1)
    line+=d;abs+=Math.abs(d);power+=dx*dx
    if(y>=step)corr+=dx*grad(i-step*32,i-step*32-1)
   }
   if(y<head){
    const v=1/(1+Math.exp(-(r[i]+offset)/soft))
    if(a<core)center+=v
    if(a>side)border+=v
    upper+=a<8?dy:-dy
   }
   if(y>=waist&&y<waist+rows&&a<core)hips+=1/(1+Math.exp(-(r[i]+offset)/soft))
  }
  dir+=Math.abs(line)
 }
 return [(gx+smooth)/(gy+smooth),dir/(abs+1),
  center/(head*2*core)-border/(head*2*(16-side)),
  upper/(head*16),hips/(rows*2*core),corr/(power+.01)]
}
function maskAdjustment(p,r,params,heightRatio){
 const weights=new Int8Array(params.buffer,params.byteOffset,8)
 const values=maskFeatures(p,r,params).concat(heightRatio)
 const score=values.reduce((s,v,i)=>s+v*weights[i],weights[7])
 return Math.max(-params[9]/100,Math.min(params[10]/100,score/params[8]))
}
// In a crowd, recover borderline detections near a person of comparable
// height. Always use the original scores to avoid cascades and order effects.
class EvidenceDetector extends MultiViewDetector {
 constructor(bytes,mask){
  super(bytes.subarray(0,-27),mask)
  this.calibration=bytes.slice(-27,-6)
  this.crowd=bytes.slice(-6)
  if(!this.calibration[8] || this.calibration[10] || !this.crowd[0])throw Error('Invalid calibration')
 }
 detect(p,w,h,limit=.7,minHeight=64){
  const [count,ref,overlap,center,scale,gain]=this.crowd
  const params=this.calibration
  const boxes=super.detect(p,w,h,Math.min(limit-gain/100,ref/100),minHeight)
  const kept=[]
  for(const b of boxes){
   const peers=boxes.filter(e=>e!==b && e.score>=ref/100 && iou(b,e)<overlap/100)
   const support=peers.length>=count && peers.some(e=>
    Math.abs(b.y+.5*b.h-e.y-.5*e.h)<center/100*b.h && Math.abs(Math.log(e.h/b.h))<scale/100)
   const cut=limit-(support?gain/100:0)
   if(b.score<cut)continue
   let score=b.score+limit-cut
   if(b.score<cut+params[9]/100){
    const patch=this.mask.predict(p,w,h,b,true)
    score+=maskAdjustment(patch.p,patch.r,params,b.h/h)
   }
   if(score>=limit)kept.push({...b,score})
  }
  return kept.sort((a,b)=>b.score-a.score)
 }
}
