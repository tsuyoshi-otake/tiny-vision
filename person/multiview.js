// Four views share one detector. Transform the center of each upright box
// back to image coordinates before pooling confidence and position.
function fourViews(det,p,w,h,minHeight,params) {
 const run=(img,phase,rotated=false)=>det.single(img,w,h,-1.7,minHeight,
  rotated&&phase===1?[1.18**-.5,.5,-.5]:phases[phase])
 const views=[run(p,params[13])]
 for(let i=0;i<3;i++){
  const angle=[1,-1,0][i]*params[12]/1000,sin=Math.sin(angle),cos=Math.cos(angle)
  const px=(a,b)=>(a-w/2)*cos+(b-h/2)*sin+w/2
  const py=(a,b)=>-(a-w/2)*sin+(b-h/2)*cos+h/2
  const buf=new Uint8Array(p.length)
  for(let y=0,j=0;y<h;y++)for(let x=0;x<w;x++,j+=4){
   const a=Math.max(0,Math.min(w-1,px(x+.5,y+.5)-.5)),b=Math.max(0,Math.min(h-1,py(x+.5,y+.5)-.5))
   const l=a|0,t=b|0,r=Math.min(w-1,l+1),v=Math.min(h-1,t+1),dx=a-l,dy=b-t
   for(let c=0;c<3;c++){
    const z=(1-dy)*((1-dx)*p[4*(w*t+l)+c]+dx*p[4*(w*t+r)+c])+dy*((1-dx)*p[4*(w*v+l)+c]+dx*p[4*(w*v+r)+c])
    buf[j+c]=Math.round(i===2?255*Math.sqrt(z/255):z)
   }
   buf[j+3]=255
  }
  views.push(run(buf,params[14+i],true).map(d=>{
   const x=d.x+d.w/2,y=d.y+d.h/2
   return {...d,x:px(x,y)-d.w/2,y:py(x,y)-d.h/2}
  }))
 }
 return views
}

// The best proposal in each view contributes at most once per group.
// Absent views contribute zero to the root mean square.
function combineViews(views,W,H,limit,params) {
 const [vote,temp,offset,cut,height,low,iso,overlap,ref,dist,span,nms]=params
 let pool=views.flatMap((v,i)=>v.map(d=>({...d,i}))).sort((a,b)=>b.score-a.score)
 const groups=[]
 while(pool.length){
  const seed=pool[0],votes=new Map([[seed.i,seed]])
  for(const q of pool)if(!votes.has(q.i)&&iou(seed,q)>=vote/100)votes.set(q.i,q)
  pool=pool.filter(q=>votes.get(q.i)!==q)
  let x=0,y=0,w=0,h=0,sum=0,sq=0
  for(const q of votes.values()){
   const a=Math.exp(temp/100*(q.score-seed.score))
   x+=a*q.x;y+=a*q.y;w+=a*q.w;h+=a*q.h;sum+=a
   sq+=Math.max(0,q.score+offset/100)**2
  }
  x/=sum;y/=sum;w/=sum;h/=sum
  const edge=Math.abs((x+w/2)/W-.5)
  w=Math.min(W,x+w)-Math.max(x,0);h=Math.min(H,y+h)-Math.max(y,0)
  if(w<1||h<1)continue
  groups.push({x:Math.max(x,0),y:Math.max(y,0),w,h,edge,rms:Math.sqrt(sq/views.length)})
 }
 const out=[]
 for(const d of groups){
  let support=-Infinity
  for(const e of groups){
   if(e===d||iou(e,d)>overlap/100)continue
   support=Math.max(support,e.rms-ref/100-dist/100*Math.log(e.h/d.h)**2)
  }
  const score=d.rms-cut/100-params[17]/100*d.edge-low/100*Math.max(0,Math.log(height/d.h))
   -iso/100*Math.max(0,Math.min(1,.5-100*support/span))+.7
  if(score>=limit)out.push({x:d.x,y:d.y,w:d.w,h:d.h,label:'person',score})
 }
 const keep=[]
 for(const q of out.sort((a,b)=>b.score-a.score))if(!keep.some(b=>iou(q,b)>nms/100))keep.push(q)
 return keep
}

class MultiViewDetector extends BodyDetector {
 constructor(bytes,mask){
  if(bytes.length!==2265)throw Error('Expected a v9 detector')
  super(bytes.subarray(0,-18),mask)
  const a=this.params=bytes.slice(-18)
  if(!a[0]||a[0]>100||!a[10]||a[11]>100||a.slice(13,17).some(k=>k>=phases.length))
    throw Error('Invalid view settings')
 }
 detect(p,w,h,limit=.7,minHeight=64){
  if(!Number.isFinite(minHeight)||minHeight<24)throw Error('Invalid minimum height')
  return combineViews(fourViews(this,p,w,h,minHeight,this.params),w,h,limit,this.params)
 }
}
