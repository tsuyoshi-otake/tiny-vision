const fs=require("fs"),sharp=require("sharp"),d=process.env.T6||'/mnt/t6'
sharp.cache(false);sharp.concurrency(1)
const {PatchHead,refineX,HumanMask,contourEvidence,cluster,appearance,iou}=Function(['person/grid','person/post','person/patchrank','person/refine','person/rerank','mask/mask'].map(k=>fs.readFileSync(k+'.js','utf8')).join('\n')+';return {PatchHead,refineX,HumanMask,contourEvidence,cluster,appearance,iou}')()
const head=new PatchHead(fs.readFileSync(process.env.POST_BIN||d+'/patch2.bin')),mask=new HumanMask(fs.readFileSync('mask/mask.bin'))
async function build(){
 const rows=[]
 for(let [part,k] of ['dev4','dev','dev5','bgdev6'].entries()){
  const key=d+'/'+k+'-0'
  let buf=fs.readFileSync(key+'.raw'),z=new Float32Array(buf.buffer,buf.byteOffset,buf.length/4)
  for(let [i,r] of fs.readFileSync(key+'.jsonl','utf8').trim().split('\n').map(JSON.parse).entries()){
   let a=[]
   for(let j=i*350*18;j<(i*350+r.count)*18;j+=18){
    const w=z[j+2],h=z[j+3]
    a.push({x:z[j]-.5*w,y:z[j+1]-.5*h,w,h,score:z[j+4],s:z[j+5]/12,f:z.subarray(j+6,j+18)})
   }
   const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer(),b=[]
   for(let v of cluster(a,r.width,r.height)){
    const q=head.score(p,r.width,r.height,v,head.predict(appearance(v,p,r.width,r.height)))
    if(q< -1.81)continue
    const e=contourEvidence(mask,p,r.width,r.height,v),x=refineX({...v,pad:v.xf[65]<Math.LN2?v.w/32:0},a),pad=x.pad
    b.push({x:x.x-pad,y:v.y,w:x.w+pad*2,h:v.h,q,e})
   }
   rows.push({part,gt:r.gt,ignore:r.ignore,b})
  }
 }
 fs.writeFileSync((process.env.CACHE7||d+'/calpad.json'),JSON.stringify(rows))
}
function score(rows,t,w){
 let tp=0,fp=0,fn=0,images=0,hits=0
 for(let r of rows){
  const a=r.b.map(b=>({...b,score:b.q+Math.max(-.5,Math.min(.5,w*Math.log(b.e/72)))})).filter(b=>b.score>=t).sort((a,b)=>b.score-a.score)
  if(r.part===3){images+=+(a.length>0);hits+=a.length;continue}
  const seen=new Set()
  for(let b of a){
   let high=.5,hit=-1
   r.gt.forEach((g,j)=>{let u=iou(b,g);if(u>=high&&!seen.has(j)){high=u;hit=j}})
   if(hit>=0){seen.add(hit);tp++}
   else if(!r.ignore.some(g=>iou(g,b)>=.5))fp++
  }
  fn+=r.gt.length-seen.size
 }
 return [w,t,200*tp/(2*tp+fp+fn),200*tp/(2*tp+fp+fn+hits),100*tp/(tp+fp),100*tp/(tp+fn),tp,fp,images,hits].map(v=>+v.toFixed(3)).join(' ')
}
;(async()=>{
 if(!process.argv[2])await build()
 const rows=JSON.parse(fs.readFileSync((process.env.CACHE7||d+'/calpad.json')))
 for(let w of [0,.2,.4,.6,.8,1,1.2,1.5,1.8,2.1,2.5])for(let i=-25;i<=25;i++)console.log(score(rows,i/20,w))
})()
