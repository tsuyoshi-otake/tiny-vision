// Read the existing development grid cache. No images or inference required.
// Input rows contain only id, width, height, GT and the v13 boxes.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=path.resolve(process.env.TV_ROOT||path.join(__dirname,'../..'))
const {scan}=require(path.join(root,'train/scale14/io.cjs'))
const release=path.join(root,'release')
const src=fs.readFileSync(path.join(release,'tiny-vision-5k-v15.js'),'utf8')
const {cluster,clipPerson,iou}=Function('module',src+';return {cluster,clipPerson,iou}')()
const c=fs.readFileSync(path.join(release,'vision-5k-v15.bin')).subarray(4932)
const cap32=process.argv.includes('--cap32')

function availability(row){
 const {width:w,height:h,gt,boxes}=row
 const raw=new Set(),top350=new Set(),extra=[]
 const links=b=>gt.flatMap((g,j)=>iou(b,g)>=.5?[j]:[])
 for(const [tag,aspect] of [['atss6',c[17]],['focus2e10',c[15]]]){
  if(!gt.length)break
  // scan() reads descending scores. Retain 60 per level as in cells().
  const counts=new Map()
  const source=scan(row,tag,aspect/100).filter(b=>{
   const n=counts.get(b.s)||0
   counts.set(b.s,n+1)
   return n<60
  })
  for(const [i,b] of source.entries()){
   const box=clipPerson(b,w,h)
   if(box.w<=0||box.h<=0)continue
   for(const j of links(box)){
    raw.add(j)
    if(i<350)top350.add(j)
   }
  }
  // The optional 32-peak trace stops before scoring or merging.
  if(cap32)for(const d of cluster(source,w,h,32)){
   const b=clipPerson(d,w,h)
   if(b.w<c[12]||b.h<c[13]||boxes.some(a=>iou(a,b)>=c[2]/100))continue
   const hits=links(b)
   if(hits.length)extra.push(hits)
  }
 }
 return {raw:[...raw],top350:[...top350],extra:cap32?extra:undefined}
}
const rows=JSON.parse(fs.readFileSync(0,'utf8'))
assert.equal(rows.length,617)
process.stdout.write(JSON.stringify(rows.map(availability)))
