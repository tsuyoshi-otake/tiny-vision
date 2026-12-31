// Bridge an asynchronous detection to the displayed frame. Coordinates are in
// the small video surface. Cache only translations between sampled frames.
class FrameMotion {
 constructor(){this.reset()}
 reset(){this.frames=[];this.w=this.h=0}
 push(rgba,w,h,time){
  if(!Number.isFinite(time)||w<1||h<1||rgba.length!==4*w*h){this.reset();return true}
  const gray=new Uint8Array(w*h)
  for(let i=0,j=0;i<gray.length;i++,j+=4)gray[i]=(rgba[j]+2*rgba[j+1]+rgba[j+2])>>2
  return this.pushGray(gray,w,h,time)
 }
 pushGray(gray,w,h,time){
  if(!Number.isFinite(time)||w<1||h<1||gray.length!==w*h){this.reset();return true}
  let prev=this.frames.at(-1),cut=false
  if(prev&&(w!==this.w||h!==this.h||time<prev.time||time-prev.time>1)){
   this.reset();prev=null;cut=true
  }
  if(prev&&prev.time===time)return false
  this.w=w;this.h=h
  if(prev){
   // Compare mean brightness of tiles. Individual pixels change even on
   // continuous motion, especially in textured clothing or crowds.
   let change=0,tiles=0
   for(let y=0;y+7<h;y+=8)for(let x=0;x+7<w;x+=8){
    let sum=0
    for(let j=y;j<y+8;j+=2)for(let i=j*w+x;i<j*w+x+8;i+=2)sum+=gray[i]-prev.gray[i]
    change+=Math.abs(sum);tiles++
   }
   if(change>tiles*16*35){this.frames=[];cut=true}
   // A slow browser can skip several callbacks without changing scenes.
   // Drop optical flow across the gap but keep pending detector work alive.
   else if(time-prev.time>.25)this.frames=[]
  }
  this.frames.push({time,gray,tracks:new Map()})
  while(this.frames.length>40||time-this.frames[0].time>1.01)this.frames.shift()
  return cut
 }
 offset(box,time){
  const f=this.frames,{x,y,w,h}=box
  if(f.length<2||!Number.isFinite(time+x+y+w+h)||w<3||h<7||
     time<f[0].time-.025||time>=f.at(-1).time||
     x+w<=0||x>=this.w||y+h<=0||y>=this.h)return [0,0]
  let i=f.length-1
  while(i&&Math.abs(f[i-1].time-time)<Math.abs(f[i].time-time))i--
  const start=f[i]
  if(Math.abs(start.time-time)>.075)return [0,0]
  const key=[x,y,w,h].join(',')
  let track=start.tracks.get(key)
  if(!track){
   track={last:start,dx:0,dy:0}
   start.tracks.set(key,track)
  }
  // A delayed first result may span several frames. Repeated calls advance
  // only over pushes since the last request, including with a fresh box object.
  while(i<f.length-1){
   if(f[i].time>=track.last.time){
    const delta=this.step(f[i].gray,f[i+1].gray,x+track.dx,y+track.dy,w,h)
    track.dx+=delta[0];track.dy+=delta[1]
    track.last=f[i+1]
   }
   i++
  }
  return [track.dx,track.dy]
 }
 step(a,b,x,y,w,h){
  const W=this.w,H=this.h,xs=[],ys=[]
  // Small local patches on the torso, silhouette and head. Keep each patch
  // independent so an occluded shoulder cannot drag the whole box along.
  const px=[.5,.25,.75,.5,.04,.96,.5],py=[.25,.4,.4,.62,.46,.46,.03]
  for(let k=0;k<7;k++){
   const u=Math.round(x+w*px[k])
   const v=Math.round(y+h*py[k])
   if(u<2||v<2||u+2>=W||v+2>=H)continue
   const pos=(v-2)*W+u-2
   let lo=255,hi=0,still=0
   for(let j=0;j<5;j++)for(let i=pos+j*W;i<pos+j*W+5;i++){
    lo=Math.min(lo,a[i]);hi=Math.max(hi,a[i]);still+=Math.abs(a[i]-b[i])
   }
   if(hi-lo<12)continue
   // Integer costs let us seed an upper bound with the stationary error
   // plus one. Equal matches retain the original raster-order tie break.
   if(!still){xs.push(0);ys.push(0);continue}
   let best=Math.min(550,still+1),dx=0,dy=0
   const l=Math.max(-4,2-u),r=Math.min(4,W-3-u)
   const top=Math.max(-4,2-v),bottom=Math.min(4,H-3-v)
   for(let j=top;j<=bottom;j++)for(let i=l;i<=r;i++){
    const shift=j*W+i
    let cost=2*(i*i+j*j)
    for(let row=0,t=pos;row<5&&cost<best;row++,t+=W){
     const z=t+shift
     cost+=Math.abs(a[t]-b[z])+Math.abs(a[t+1]-b[z+1])+Math.abs(a[t+2]-b[z+2])+
           Math.abs(a[t+3]-b[z+3])+Math.abs(a[t+4]-b[z+4])
    }
    if(cost<best){best=cost;dx=i;dy=j}
   }
   if(best>=550)continue
   // Estimate subpixel motion from the two neighbouring patch errors.
   // An exact match stays at its integer displacement.
   const center=best-2*(dx*dx+dy*dy)
   function refine(step){
    if(!center)return 0
    let left=0,right=0
    const shift=dy*W+dx
    for(let j=0;j<5;j++)for(let i=pos+j*W;i<pos+j*W+5;i++){
     left+=Math.abs(a[i]-b[i+shift-step])
     right+=Math.abs(a[i]-b[i+shift+step])
    }
    const slope=Math.max(left,right)-center
    return slope>24?Math.max(-.5,Math.min(.5,(left-right)/(2*slope))):0
   }
   xs.push(dx+(dx>l&&dx<r?refine(1):0))
   ys.push(dy+(dy>top&&dy<bottom?refine(W):0))
  }
  if(xs.length<2)return [0,0]
  const median=list=>{
   list.sort((a,b)=>a-b)
   const n=list.length
   return (list[(n-1)>>1]+list[n>>1])*.5
  }
  return [median(xs),median(ys)]
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=FrameMotion
