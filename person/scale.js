// Reconstruct two branches from the base detector and the packed deltas.
function alternateGrids(bytes,deltas){
 const {raw}=expandDetector(bytes)
 function grid(data,start,affine){
  const a=raw.slice()
  const pos=unpackCodes(data,a,start)
  if(data.length-pos!==a.length-affine)throw Error('Invalid grid suffix')
  a.set(data.subarray(pos),affine)
  return new GridNet(a)
 }
 return [grid(deltas.subarray(0,312),1269,1941),grid(deltas.subarray(312),837,1909)]
}

// Both auxiliary classifiers use the same pixels and first two convolutions.
function scanPyramid(grids,p,w,h,cfg){
 const f=integral(p,w,h),raw=[[],[]]
 for(let s=cfg[0]/10;s<h/8;s*=cfg[1]/100){
  const g=layer(f,w,h,s,p)
  if(g.U<9||g.V<15)continue
  const [a,b]=grids[0].pair(g,grids[1])
  raw[0].push(...cells(a,g.U,s,0,0,1,cfg[17]/100))
  raw[1].push(...cells(b,g.U,s,0,0,1,cfg[15]/100))
 }
 return raw
}

function scaleScore(x,weights){
 const view=new DataView(weights.buffer,weights.byteOffset,165)
 let i=0,z=view.getFloat32(161,true)
 for(const [end,at] of [[45,153],[153,157]]){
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
 const {config:c,person,grids,rank,headWeights}=model
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 const streams=scanPyramid(grids,p,w,h,c),candidates=[]
 for(const [i,raw] of streams.entries()){
  const peaks=scalePeaks(person,p,w,h,raw,c[12],c[13],c[14])
  const weights=rank.subarray(i*165,i*165+165)
  for(const peak of peaks){
   const b=peak.b
   if(base.some(a=>iou(a,b)>=overlap))continue
   const x=peakVector(p,w,h,b,peak,peaks,base,true)
   let z=scaleScore(x,weights)+c[i?16:4]/100
   // A hidden head never reduces the score.
   if(z<-(c[5]/100)*c[7])continue
   if(c[5]){
    const head=headLikelihood(p,w,h,b,headWeights)
    z+=c[5]/100*Math.max(0,Math.min(c[7],head-c[6]/100))
   }
   if(z>=0)candidates.push({...b,score:.7+z})
  }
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
