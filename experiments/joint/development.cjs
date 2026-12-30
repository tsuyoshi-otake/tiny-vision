// Cache the fixed post-refinement geometry, signed contour evidence and
// appearance vectors from one (unshifted) view. Only development images.
const fs=require('fs'),sharp=require('sharp')
sharp.concurrency(1);sharp.cache(false)
const src=process.env.POST_ROOT||require('path').resolve(__dirname,'..'),t=process.env.T8||'.'
const code=['person/grid.js','person/post.js','person/patchrank.js','person/refine.js','person/rerank.js','mask/mask.js'].map(k=>fs.readFileSync(src+'/'+k,'utf8')).join('\n')
const {cluster,appearance,patchVector,refineX,contourEvidence,HumanMask}=Function(code+';return {cluster,appearance,patchVector,refineX,contourEvidence,HumanMask}')()
const mask=new HumanMask(fs.readFileSync(src+'/mask/mask.bin'))
;(async()=>{
 for(let key of ['dev4','dev','dev5','bgdev6']){
  const base=t+'/'+key+'-0'
  const rows=fs.readFileSync(base+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
  const data=fs.readFileSync(base+'.raw'),z=new Float32Array(data.buffer,data.byteOffset,data.length/4)
  const fd=fs.openSync(key+'.dev','w')
  for(let [i,r]of rows.entries()){
   const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   const boxes=[]
   for(let k=0;k<r.count;k++){
    const j=(350*i+k)*18,w=z[j+2],h=z[j+3]
    boxes.push({x:z[j]-w/2,y:z[j+1]-h/2,w,h,score:z[j+4],s:z[j+5]/12,f:z.subarray(j+6,j+18)})
   }
   for(let b of cluster(boxes,r.width,r.height)){
    const a=appearance(b,p,r.width,r.height)
    const f=patchVector(p,r.width,r.height,b)
    const h=refineX({...b,pad:b.xf[65]<Math.LN2?b.w/32:0},boxes)
    const ev=Math.log(Math.max(1e-10,contourEvidence(mask,p,r.width,r.height,b))/72)
    const rec=new Float32Array([i,h.x-h.pad,h.y,h.w+h.pad*2,h.h,ev,...a,...f])
    if(rec.length!==338||rec.some(v=>!Number.isFinite(v)))throw Error('Invalid feature data')
    fs.writeSync(fd,Buffer.from(rec.buffer))
   }
  }
  fs.closeSync(fd)
  console.log(key,rows.length,Math.round(process.memoryUsage().rss/1e6))
 }
})()
