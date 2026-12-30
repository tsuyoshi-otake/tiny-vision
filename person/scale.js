// The first 3 convolutions use the original grid weights. Only the
// last 1536 three-bit codes, 16 scale/bias pairs and output head differ.
function alternateGrid(bytes,tail){
 const {raw}=expandDetector(bytes)
 raw.set(tail.subarray(0,576),1269)
 raw.set(tail.subarray(576,670),1941)
 return new GridNet(raw)
}

// One pass on the original pixels. Scales are independent of the main
// pass so an image with no accepted detection still gets a second look.
function scanPyramid(grid,p,w,h,cfg){
 const f=integral(p,w,h),raw=[]
 for(let s=cfg[0]/10;s<h/8;s*=cfg[1]/100){
  const g=layer(f,w,h,s,p)
  if(g.U>=9&&g.V>=15)raw.push(...cells(grid.run(g),g.U,s))
 }
 return raw
}

// Separate int8 scales for context, cluster statistics, gradients and color.
function scaleScore(x,weights){
 const view=new DataView(weights.buffer,weights.byteOffset,733)
 let i=0,z=view.getFloat32(729,true)
 for(const [end,at] of [[45,713],[153,717],[601,721],[713,725]]){
  let sum=0
  for(;i<end;i++)sum+=x[i]*view.getInt8(i)
  z+=sum*view.getFloat32(at,true)
 }
 return z
}

function mergeScale(base,candidates,overlap){
 const found=[]
 for(const b of candidates.sort((a,b)=>b.score-a.score)){
  if(!found.some(e=>iou(b,e)>=overlap))found.push(b)
 }
 // Keep the original weak detections available when lowering the cutoff.
 return base.filter(b=>b.score>=.7||!found.some(e=>iou(b,e)>=overlap))
   .concat(found).sort((a,b)=>b.score-a.score)
}

function scaleAdditions(model,p,w,h,boxes){
 const {config:c,person,second,rank,headWeights}=model
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 const raw=scanPyramid(second,p,w,h,c)
 const peaks=scalePeaks(person,p,w,h,raw,c[12],c[13])
 const candidates=[]
 for(const peak of peaks){
  const b=peak.b
  if(base.some(a=>iou(a,b)>=overlap))continue
  const x=peakVector(p,w,h,b,peak,peaks,base)
  let z=scaleScore(x,rank)+c[4]/100
  // A missing head never reduces a person's score. Skip the patch scan
  // if even the largest possible bonus cannot change the decision.
  if(z<-(c[5]/100)*c[7])continue
  if(c[5]){
   const head=headLikelihood(p,w,h,b,headWeights)
   z+=c[5]/100*Math.max(0,Math.min(c[7],head-c[6]/100))
  }
  if(z>=0)candidates.push({...b,score:.7+z})
 }
 return mergeScale(boxes,candidates,overlap)
}

// Spend the saved patch shifts on two finer scales in the middle band.
// Grid coordinates stay relative to the full frame, including at the edges.
function smallVideo(net,p,w,h,limit,c){
 const f=integral(p,w,h),raw=[]
 for(const s of [c[8]/10,c[9]/10]){
  if(s>=h/9.6)continue
  const oy=Math.max(0,Math.floor(c[10]/100*h/s)-5)
  const end=Math.min(Math.ceil(c[11]/100*h/s)+10,Math.ceil(h/s)+4)
  const g=layer(f,w,h,s,p,0,oy,0,end-oy)
  if(g.U>=9&&g.V>=15)raw.push(...cells(net.net.run(g),g.U,s,0,oy))
 }
 raw.push(...net.raw(p,w,h,64,1.18,true,[1,0,0],f))
 return net.combine([voteRank(net,raw,p,w,h,-1.7,true)],h,limit)
}
