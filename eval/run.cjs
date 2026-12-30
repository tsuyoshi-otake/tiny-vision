// Evaluate independently of threshold selection. Unmatched detections overlapping ignored annotations are excluded on COCO.
const s=require('fs'),sharp=require('sharp'),base=process.env.TEACH||'/tmp/teach'
const tag=process.argv[2],mode=process.argv[3]||'all'
const js=f=>s.readFileSync(f,'utf-8'),old=tag==='v7'
const {BodyDetector,HumanMask,iou}=Function(js(old?'ref/detector.js':'person/detector.js')+'\n'+js('mask/mask.js')+';return {BodyDetector,HumanMask,iou}')()
const weights=s.readFileSync(old?'ref/vision-3k-v7.bin':'release/vision-3k-v8.bin')
const n=weights.length-772
const mask=new HumanMask(weights.subarray(n,weights.length-276)),det=new BodyDetector(weights.subarray(0,n),mask)
sharp.concurrency(1);sharp.cache(false)
async function run(set){
 const reuse=tag==='strict'&&process.env.REUSE==='1'?JSON.parse(js('results/v8-'+set+'.json')).rows:null
 let rows=JSON.parse(js(base+'/eval/'+set+'.json')),res=[]
 for(const r of rows){
  if(res.length%100===0)console.log(tag,set,res.length)
  let {data:p,info:{width:w,height:h}}=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const gt=s.readFileSync(base+'/eval/'+r.key+'.raw')
  if(gt.length!==h*w+2048*r.gt.length)throw Error(r.key)
  if(reuse&&reuse[res.length].key!==r.key)throw Error('inconsistent sample')
  const boxes=reuse?reuse[res.length].boxes.filter(b=>b[4]>=1.2).map(([x,y,w,h,score])=>({x,y,w,h,score})):det.detect(p,w,h,tag==='strict'?1.2:.7,64)
  const m=new Uint8Array(w*h),seen=new Set()
  let fp=0,ignored=0,oracle=0
  for(let b of boxes){
   let found=-1,high=.5
   r.gt.forEach((g,i)=>{let sc=iou(g,b);if(!seen.has(i)&&sc>=high){found=i;high=sc}})
   if(found>=0)seen.add(found)
   else if(r.ignore.some(g=>iou(b,g)>=.5))ignored++
   else fp++
   const z=mask.predict(p,w,h,b)
   for(let y=Math.max(0,Math.ceil(b.y-.5));y<Math.min(h,b.y+b.h-.5);y++)for(let x=Math.max(0,Math.ceil(b.x-.5));x<Math.min(w,b.x+b.w-.5);x++)
      m[y*w+x]|=z[Math.floor((y+.5-b.y)/b.h*64)*32+Math.floor((x+.5-b.x)/b.w*32)]
  }
  for(let [i,g] of r.gt.entries()){
   const z=mask.predict(p,w,h,{x:g.x+g.w/2-g.h/4,y:g.y,w:g.h*.5,h:g.h})
   let a=0,b=0
   for(let j=0;j<2048;j++){let bit=gt[w*h+2048*i+j];a+=z[j]&bit;b+=z[j]|bit}
   oracle+=a/Math.max(b,1)
  }
  let inter=0,union=0
  for(let i=0;i<w*h;i++)if(gt[i]!==255){
    inter+=+(gt[i]&&m[i]||0);union+=+(!!(m[i]||gt[i]))
  }
  res.push({key:r.key,n:r.gt.length,tp:seen.size,fp,ignored,inter,union,oracle,boxes:boxes.map(b=>[b.x,b.y,b.w,b.h,b.score])})
 }
 let sum=k=>res.reduce((a,b)=>a+b[k],0),tp=sum('tp'),fp=sum('fp'),n=sum('n')
 let metrics={tag,set,images:rows.length,tp,fp,fn:n-tp,n,all:tp+fp+sum('ignored'),precision:tp/(tp+fp),recall:tp/n,F1:2*tp/(tp+fp+n),IoU:sum('inter')/sum('union'),oracle:sum('oracle')/n}
 console.log(metrics)
 s.writeFileSync('results/'+tag+'-'+set+'.json',JSON.stringify({metrics,rows:res}))
}
;(async()=>{for(let name of (mode==='all'?['check8','val8','penn','shibuya']:[mode]))await run(name)})()
