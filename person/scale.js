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

function needsFine(model,boxes){
 let count=0
 for(const b of boxes)if(b.score>=.7&&++count>=model.config[26])return true
 return false
}

// Count only levels large enough to produce cells. The CPU consumes each
// level immediately, while WebGPU batches the same levels in scan order.
function* photoLevels(cfg,p,w,h,useFine,gpu=false){
 const f=integral(p,w,h)
 let level=0
 for(let s=cfg[0]/10;s<h/8;s*=cfg[1]/100){
  const g=layer(f,w,h,s,p,0,0,0,0,gpu)
  if(g.U<9||g.V<15)continue
  yield {g,s,extra:useFine&&level<cfg[27]}
  level++
 }
}

function photoPyramid(model,p,w,h,useFine,gpu=false){
 return Array.from(photoLevels(model.config,p,w,h,useFine,gpu))
}

// Keep the standalone scan signature used by training scripts.
function scanPyramid(grids,p,w,h,cfg,fine){
 const raw=[[],[],[]]
 for(const {g,s,extra} of photoLevels(cfg,p,w,h,!!fine)){
  const [a,b,c]=grids[0].pair(g,grids[1],extra?fine:null)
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

function scaleAdditions(model,p,w,h,boxes,verify=true,empty=[],detail=[],providedStreams=null){
 const {config:c,person,grids,rank,headWeights}=model
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 const streams=providedStreams??scanPyramid(grids,p,w,h,c,needsFine(model,base)?person.net:null)
 const candidates=[],pyramids=[]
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
 if(detail.length&&(verify==='support'||base.length>=model.scene[0])){
  const add=peers22(model,p,w,h,base,evidence,detail,merged,model.peerWeights,verify==='support'?null:model.scene)
  if(add.length)merged=mergeScale(merged,add,overlap)
 }
 const kept=merged.filter(b=>
  !source.has(b)||keepBase(model,p,w,h,source.get(b),base,evidence,verify==='support'))
 if(verify==='support')return kept
 const pairs=overlap24(w,h,boxes,evidence,detail,kept,overlap,model.pair)
 return pairs.length?mergeScale(kept,pairs,overlap):kept
}

// Both video engines use the same scales, crop and branch selection.
// The CPU consumes levels one at a time. WebGPU batches all valid levels.
function videoPyramid(model,p,w,h,crowds,emit,gpu=false){
 const c=model.config,f=integral(p,w,h)
 let level=0
 function collect(g,s,oy=0){
  if(g.U>=9&&g.V>=15)emit(g,s,oy,crowds&&level++%model.video[0]===0)
 }
 for(const s of [c[8]/10,c[9]/10]){
  if(s>=h/9.6)continue
  const oy=Math.max(0,Math.floor(c[10]/100*h/s)-5)
  const end=Math.min(Math.ceil(c[11]/100*h/s)+10,Math.ceil(h/s)+4)
  collect(layer(f,w,h,s,p,0,oy,0,end-oy,gpu),s,oy)
 }
 for(let s=6;s<h/9.6;s*=1.18)collect(layer(f,w,h,s,p,0,0,0,0,gpu),s)
}

// A and the base network have identical first three convolutions.
function smallVideo(model,p,w,h,limit,crowds){
 const raw=[],aux=[],net=model.person.net,a=model.grids[0]
 videoPyramid(model,p,w,h,crowds,(g,s,oy,extra)=>{
  let b
  if(extra){
   let z
   if(!!net.wasm===!!a.wasm){
    const pair=net.forward(g.m,g.U,g.V,0,null,a)
    b=pair[0];z=pair[2]
   }else{b=net.run(g);z=a.run(g)}
   aux.push(...cells(z,g.U,s,0,oy,1,model.config[17]/100))
  }else b=net.run(g)
  raw.push(...cells(b,g.U,s,0,oy))
 })
 return videoBoxes(model,p,w,h,limit,crowds,raw,aux)
}
function videoBoxes(model,p,w,h,limit,crowds,raw,aux){
 const {config:c,person:net}=model,[,minimum,margin]=model.video
 const boxes=net.combine([voteRank(net,raw,p,w,h,-1.7,true)],h,-Infinity)
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 if(!crowds||base.length<minimum)return boxes.filter(b=>b.score>=limit)
 const peaks=scalePeaks(net,p,w,h,aux,c[12],c[13],c[14])
 const add=[]
 for(const peak of peaks){
  const b=peak.b
  if(base.some(e=>iou(e,b)>=overlap))continue
  const x=peakVector(p,w,h,b,peak,peaks,base,true)
  const [gain,bonus]=distanceTerms(c,b,h,base.length)
  let z=scaleScore(x,model.rank[0])+c[4]/100+bonus
  if(z< -gain*c[7]-margin/100)continue
  const head=headLikelihood(p,w,h,b,model.headWeights)
  z+=gain*Math.max(0,Math.min(c[7],head-c[6]/100))
  if(z>=0)add.push({...b,score:.7+z})
  else if(z>=-margin/100){
   // Near the cutoff require agreement with a weak primary detection.
   let best=0,peer
   for(const e of boxes)if(e.score<.7){
    const u=iou(b,e)
    if(u>=overlap&&u+e.score>best){peer=e;best=u+e.score}
   }
   if(best>=.7&&!base.some(e=>iou(e,peer)>=overlap))
    add.push({...peer,score:.7+z+margin/100})
  }
 }
 return mergeScale(boxes,add,overlap).filter(b=>b.score>=limit)
}
