// rawDetail contains every detailSamples result, including accepted ones,
// with b.score replaced by detailScore(X,weights)+config[23]/100.
function peerVector22(model,p,w,h,q,base,evidence,rawDetail,bytes){
 const x=baseEvidence(model,p,w,h,q,base,evidence)
 const [size,,,,,,pivot,span,low,high]=bytes.subarray(92)
 const limit=model.config[2]/100
 function support(boxes){
  let best=0,score=0,max=-high,mass=0,count=0
  for(const b of boxes){
   const u=iou(q,b)
   if(u>best){best=u;score=u*b.score}
   if(u>=limit){max=Math.max(max,b.score);count++}
   mass+=u*u/(1+Math.exp(-b.score))
  }
  return [best,score,max,mass,count]
 }
 const d=support(rawDetail)
 const small=Math.max(0,Math.min(1,(pivot-q.h)/span))
 const v=[q.score,Math.log(q.h/size),x[0],...x.slice(20,25),small,small*q.score,
  Math.log1p(d[4]),d[2],d[3],...x.slice(0,3),...x.slice(6,19),...x.slice(19,27),...x.slice(43,55)]
 const t=evidence.map(peaks=>support(peaks.map(e=>e.b)))
 const mean=z=>z.reduce((a,b)=>a+b,0)/z.length
 const std=z=>{const m=mean(z);return Math.sqrt(mean(z.map(s=>(s-m)**2)))}
 const col=i=>t.map(a=>a[i])
 const u=col(0),score=col(1).map(z=>Math.max(-low,Math.min(high,z)))
 for(let j=0;j<4;j++)v.push(Math.max(...col(j)))
 for(let j=0;j<4;j++)v.push(mean(col(j)))
 v.push(std(score),std(u),Math.max(...score)-Math.min(...score))
 const best=55+8*u.indexOf(Math.max(...u))
 v.push(...x.slice(best,best+8))
 for(let j=55;j<63;j++)v.push((x[j]+x[j+8]+x[j+16]+x[j+24])/4)
 for(let j=55;j<63;j++)v.push(Math.abs(x[j]-x[j+8]))
 return v
}

function peerScore22(bytes,v,box,count,scene=null){
 const [size,margin,minimum,small,large,blend]=bytes.subarray(92)
 if(scene&&(box.h>=size||count<scene[0]))return -Infinity
 if(box.h>=size&&count<minimum)return -Infinity
 const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
 let s=0
 for(let j=0;j<84;j++)s+=v[j]*d.getInt8(j)
 const threshold=scene?scene[1]:box.h<size?small:large
 const z=s*d.getFloat32(84,true)+d.getFloat32(88,true)-Math.log(threshold/(100-threshold))
 if(box.h>=size)return z
 const raw=box.score+margin/100
 // Standard requires support from both the candidate and the other grids.
 return raw+blend/100*(scene?z-raw:Math.max(0,z-raw))
}

// Call with the four pyramids and merged boxes BEFORE keepBase.
// Return additions only. The scores of all prior detections stay fixed.
function peers22(model,p,w,h,base,evidence,rawDetail,merged,bytes,scene=null){
 if(bytes.length!==102)throw Error('Invalid peer model')
 const c=model.config,limit=c[2]/100,kept=merged.filter(b=>b.score>=.7)
 const candidates=[],found=[]
 for(const b of rawDetail){
  const q=clipPerson(b,w,h)
  if(scene&&q.h>=bytes[92])continue
  if(q.w<c[12]||q.h<c[13]||q.h>=bytes[92]&&base.length<bytes[94])continue
  if(base.some(a=>iou(q,a)>=limit)||kept.some(a=>iou(q,a)>=limit))continue
  const v=peerVector22(model,p,w,h,q,base,evidence,rawDetail,bytes)
  const z=peerScore22(bytes,v,q,base.length,scene)
  if(z>=0)candidates.push({...q,score:.7+z})
 }
 for(const q of candidates.sort((a,b)=>b.score-a.score))
  if(!found.some(a=>iou(q,a)>=limit))found.push(q)
 return found
}
