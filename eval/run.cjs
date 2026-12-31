// Evaluate independently of threshold selection. Unmatched detections overlapping ignored annotations are excluded on COCO.
const s=require('fs'),sharp=require('sharp'),base=process.env.TEACH||'/tmp/teach'
const tag=process.argv[2]||'v25',mode=process.argv[3]
const js=f=>s.readFileSync(f,'utf-8')
const iou=Function(js('person/grid.js')+';return iou')()
const load=require('./model.cjs'),net=load(tag)
const {source,options}=load.preset(tag)
const mask=['v13','v14','v15','v16','v17','v18','v19','v20','v21','v22','v23','v24','v25'].includes(source)?null:net.mask
sharp.concurrency(1);sharp.cache(false)
async function run(set){
 const reuse=tag!==source&&options.threshold===1.2&&process.env.REUSE==='1'?JSON.parse(js('results/'+source+'-'+set+'.json')).rows:null
 let rows=JSON.parse(js(base+'/eval/'+set+'.json')),res=[]
 for(const r of rows){
  if(res.length%100===0)console.log(tag,set,res.length)
  let {data:p,info:{width:w,height:h}}=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const gt=mask?s.readFileSync(base+'/eval/'+r.key+'.raw'):null
  if(mask&&gt.length!==h*w+2048*r.gt.length)throw Error(r.key)
  if(reuse&&reuse[res.length].key!==r.key)throw Error('inconsistent sample')
  const boxes=reuse?reuse[res.length].boxes.filter(b=>b[4]>=options.threshold).map(([x,y,w,h,score])=>({x,y,w,h,score})):net.run(p,w,h,mask?{...options,masks:false}:options)
  const m=mask?new Uint8Array(w*h):null,seen=new Set()
  let fp=0,ignored=0,oracle=0
  for(let b of boxes){
   let found=-1,high=.5
   r.gt.forEach((g,i)=>{let sc=iou(g,b);if(!seen.has(i)&&sc>=high){found=i;high=sc}})
   if(found>=0)seen.add(found)
   else if(r.ignore.some(g=>iou(b,g)>=.5))ignored++
   else fp++
   if(!mask)continue
   const z=mask.predict(p,w,h,b)
   for(let y=Math.max(0,Math.ceil(b.y-.5));y<Math.min(h,b.y+b.h-.5);y++)for(let x=Math.max(0,Math.ceil(b.x-.5));x<Math.min(w,b.x+b.w-.5);x++)
      m[y*w+x]|=z[Math.floor((y+.5-b.y)/b.h*64)*32+Math.floor((x+.5-b.x)/b.w*32)]
  }
  if(mask)for(let [i,g] of r.gt.entries()){
   const z=mask.predict(p,w,h,{x:g.x+g.w/2-g.h/4,y:g.y,w:g.h*.5,h:g.h})
   let a=0,b=0
   for(let j=0;j<2048;j++){let bit=gt[w*h+2048*i+j];a+=z[j]&bit;b+=z[j]|bit}
   oracle+=a/Math.max(b,1)
  }
  let inter=0,union=0
  if(mask)for(let i=0;i<w*h;i++)if(gt[i]!==255){
    inter+=+(gt[i]&&m[i]||0);union+=+(!!(m[i]||gt[i]))
  }
  res.push({key:r.key,n:r.gt.length,tp:seen.size,fp,ignored,...(mask?{inter,union,oracle}:{}),boxes:boxes.map(b=>[b.x,b.y,b.w,b.h,b.score])})
 }
 let sum=k=>res.reduce((a,b)=>a+b[k],0),tp=sum('tp'),fp=sum('fp'),n=sum('n')
 let metrics={tag,set,images:rows.length,tp,fp,fn:n-tp,n,all:tp+fp+sum('ignored'),precision:tp/(tp+fp||1),recall:tp/(n||1),F1:2*tp/(tp+fp+n||1)}
 if(mask)Object.assign(metrics,{IoU:sum('inter')/sum('union'),oracle:sum('oracle')/n})
 console.log(metrics)
 s.writeFileSync('results/'+tag+'-'+set+'.json',JSON.stringify({metrics,rows:res}))
}
// The photo replay prepares just these two splits. The optional historical
// corpora are still available through the explicit 'all' mode.
const photos=['check8','val8']
const sets=mode==='all'||(!mode&&!['v12','v13','v14','v15','v16','v17','v18','v19','v20','v21','v22','v23','v24','v25'].includes(source))?[...photos,'penn','shibuya']:mode?[mode]:photos
;(async()=>{for(const name of sets)await run(name)})()
