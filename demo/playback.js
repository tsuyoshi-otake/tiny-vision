// Keep the detector's timestamps, IDs and true observation history intact.
// Track pixels between detections in a separate low-resolution coordinate space.
class PlaybackOverlay {
 constructor(){this.motion=new FrameMotion();this.reset()}
 reset(){
  this.motion.reset()
  this.tracks=new Map()
  this.previous=null
 }
 threshold(score){
  // Preserve smooth motion for detections that still qualify, but only a
  // fresh result at this setting can start a new bridge.
  for(const [id,t] of this.tracks){
   if(t.missed!=null||t.box.score<score)this.tracks.delete(id)
   else t.confirmed=false
  }
 }
 observe(boxes,time,scaleX,scaleY,now=time){
  const next=new Map()
  for(const b of boxes){
   const prior=this.tracks.get(b.id)
   const probe={x:b.x*scaleX,y:b.y*scaleY,w:b.w*scaleX,h:b.h*scaleY}
   const shown=prior?.shown||{x:b.x,y:b.y,w:b.w,h:b.h}
   next.set(b.id,{box:b,probe,shown,scaleX,scaleY,time,first:!prior,confirmed:b.trail?.length>=2})
  }
  // Allow a single missed reply. Measure from its arrival in media time,
  // not the older frame timestamp used to look up optical flow.
  for(const [id,t] of this.tracks){
   if(!t.confirmed||next.has(id))continue
   next.set(id,{...t,box:{...t.box,mask:undefined},missed:now,confirmed:false})
  }
  this.tracks=next
 }
 frame(time){
  const dt=this.previous===null?0:Math.max(0,time-this.previous)
  this.previous=time
  const out=[]
  for(const t of this.tracks.values()){
   const {box,shown,missed}=t
   if(missed!=null&&(time<missed||time>=missed+.2)){
    this.tracks.delete(box.id)
    continue
   }
   const [dx,dy]=this.motion.offset(t.probe,t.time)
   const x=box.x+dx/t.scaleX,y=box.y+dy/t.scaleY
   // Converge in media time, independent of screen refresh rate. Snap on
   // discontinuities instead of sweeping an unrelated ID across the frame.
   const jump=Math.abs(x-shown.x)>box.w||Math.abs(y-shown.y)>box.h/2
   const k=t.first||jump?1:1-Math.exp(-dt/.048)
   t.first=false
   shown.x+=k*(x-shown.x);shown.y+=k*(y-shown.y)
   shown.w+=k*(box.w-shown.w);shown.h+=k*(box.h-shown.h)
   const d={...box,...shown}
   if(missed!=null)d.estimateAlpha=.8*(1-(time-missed)/.2)
   out.push(d)
  }
  return out
 }
}
