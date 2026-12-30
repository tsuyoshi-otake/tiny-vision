// Reconstruct two branches from the base detector and the packed deltas.
function alternateGrids(bytes,deltas){
 const {raw}=expandDetector(bytes)
 function grid(data,start,affine,ref){
  const a=ref.slice()
  const pos=unpackCodes(data,a,start)
  if(data.length-pos!==a.length-affine)throw Error('Invalid grid suffix')
  a.set(data.subarray(pos),affine)
  return a
 }
 // The two learned suffixes are more similar to one another. Their
 // affine parameters are still absolute values in each block.
 const a=grid(deltas.subarray(0,312),1269,1941,raw)
 const b=grid(deltas.subarray(312),837,1909,a)
 return [new GridNet(a),new GridNet(b)]
}

// Both auxiliary classifiers use the same pixels and first two convolutions.
function scanPyramid(grids,p,w,h,cfg,fine){
 const f=integral(p,w,h),raw=[[],[],[]]
 let levels=0
 for(let s=cfg[0]/10;s<h/8;s*=cfg[1]/100){
  const g=layer(f,w,h,s,p)
  if(g.U<9||g.V<15)continue
  const [a,b,c]=grids[0].pair(g,grids[1],levels++<cfg[27]?fine:null)
  if(c)raw[2].push(...cells(c,g.U,s,0,0,1,cfg[17]/100))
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

// Raise the head bonus gradually for close-ups. Relax the small-person
// margin where other detections already support a group in the scene.
function distanceTerms(c,b,h,count){
 const clip=v=>Math.max(0,Math.min(1,v))
 const near=clip((b.h/h-c[19]/100)*c[20])
 const small=clip((c[22]-b.h)/c[23])
 const group=clip(Math.log1p(count)-c[24]/100)
 return [c[5]/100+c[18]/100*near,c[21]/100*small*group]
}

// Reuse the original detector at the finest scales in group photos.
// The last feature is the same bounded head-and-shoulder score as in A/B.
function fineScore(x,view,c,head){
 let sum=0
 for(let i=0;i<45;i++)sum+=x[i]*view.getInt8(i)
 sum+=Math.max(0,Math.min(c[7],head-c[6]/100))*view.getInt8(45)
 return sum*view.getFloat32(46,true)+view.getFloat32(50,true)+(c[28]+c[29]*x[17])/100
}

function scaleAdditions(model,p,w,h,boxes,verify=true,empty=[],detail=[]){
 const {config:c,person,grids,rank,headWeights}=model
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 const fine=base.length>=c[26]?person.net:null
 const streams=scanPyramid(grids,p,w,h,c,fine),candidates=[],pyramids=[]
 const [group,cap,nms,penalty]=model.peaks
 let finePeaks=[]
 function rankPeaks(i,peaks,output,protectedBoxes,margin){
  for(const peak of peaks){
   const b=peak.b
   if(base.some(a=>iou(a,b)>=overlap)||protectedBoxes.some(a=>iou(a,b)>=overlap))continue
   const x=peakVector(p,w,h,b,peak,peaks,base,true)
   if(i===2){
    const z=fineScore(x,model.fine,c,headLikelihood(p,w,h,b,headWeights))
    if(z>=0)output.push({...b,score:.7+z})
    continue
   }
   const [gain,bonus]=distanceTerms(c,b,h,base.length)
   let z=scaleScore(x,rank[i])+c[i?16:4]/100+bonus-margin
   // A hidden head never reduces the score.
   if(z<-gain*c[7])continue
   if(gain){
    const head=headLikelihood(p,w,h,b,headWeights)
    z+=gain*Math.max(0,Math.min(c[7],head-c[6]/100))
   }
   if(z>=0)output.push({...b,score:.7+z})
  }
 }
 for(const [i,raw] of streams.entries()){
  const count=i===1&&base.length>=group?cap:c[14]
  const peaks=scalePeaks(person,p,w,h,raw,c[12],c[13],count)
  if(i<2)pyramids.push(peaks)
  else finePeaks=peaks
  rankPeaks(i,peaks,candidates,[],0)
 }
 const accepted=new Set(base),source=new Map()
 const found=mergeScale(boxes,candidates,overlap).map(b=>{
  if(!accepted.has(b))return b
  const voted=voteSize(b,pyramids,w,h,overlap,c[25])
  if(verify)source.set(voted,b)
  return voted
 })
 // Reuse A's cells to find distinct peaks lost during averaging. Never
 // replace a detection already accepted at the default threshold.
 const local=scalePeaks(person,p,w,h,streams[0],c[12],c[13],c[14],nms/100)
 const extra=[]
 rankPeaks(0,local,extra,found.filter(b=>b.score>=.7),penalty/100)
 let merged=mergeScale(found,extra,overlap)
 if(!base.length&&empty.length){
  // Keep the first pass fixed. mergeScale also removes the original
  // weak boxes replaced by the new candidates at lower display cutoffs.
  const accepted=merged.filter(b=>b.score>=.7)
  const add=empty.filter(b=>!accepted.some(a=>iou(a,b)>=overlap))
  if(add.length)merged=mergeScale(merged,add,overlap)
 }
 if(!verify)return merged
 const evidence=[...pyramids,local,finePeaks]
 if(verify==='support'&&detail.length){
  const add=peers22(model,p,w,h,base,evidence,detail,merged,model.peerWeights)
  if(add.length)merged=mergeScale(merged,add,overlap)
 }
 return merged.filter(b=>
  !source.has(b)||keepBase(model,p,w,h,source.get(b),base,evidence,verify==='support'))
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
