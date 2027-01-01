// Collect a supplemental proposal for each distinct peak in a full-height scan.
function scalePeaks(detector,p,w,h,raw,minW=5,minH=24,cap=15,local=0){
 const out=[]
 for(const d of cluster(raw,w,h,cap,local)){
  // Clipping and the size test do not depend on patch appearance.
  const b=clipPerson({x:d.x,y:d.y,w:d.w,h:d.h,score:0,label:'person'},w,h)
  if(!(b.w>=minW&&b.h>=minH))continue
  const q=detector.head.predict(appearance(d,p,w,h))
  b.score=detector.head.score(p,w,h,d,q)+.7-detector.head.threshold
  out.push({b,q,x:d.xf})
 }
 return out
}
function peakVector(p,w,h,b,peak,pyramid,base,compact=false){
 const context=extraFeatures(b,3,[],[],[[],[]],base,p,w,h)
 const row=context.slice(2,24).concat(context.slice(32))
 const x=b.x+b.w/2,y=b.y+b.h/2
 let other=-8,top=-8,near=0,close=0,align=0,above=0
 for(const e of pyramid)if(e!==peak){
  const a=e.b,dy=(y-a.y-a.h/2)/b.h,dx=(x-a.x-a.w/2)/b.h,dh=Math.log(a.h/b.h)
  const prob=1/(1+Math.exp(-a.score))
  top=Math.max(top,a.score)
  if(Math.abs(dx)<.25)above=Math.max(above,prob)
  if(iou(b,a)>.2){other=Math.max(other,a.score);continue}
  const sim=prob*Math.exp(-2*dx*dx-4*dh*dh)
  near+=sim;close=Math.max(close,sim)
  align+=sim*Math.exp(-30*dy*dy)
 }
 row.push(other,top,above,Math.log1p(near),close,Math.log1p(align),peak.q)
 return compact?row.concat(peak.x):row.concat(peak.x,...patchDescriptor(p,w,h,b))
}
