// Re-sample native grid phases, with positive windows, random backgrounds and frozen v7 proposals.
const fs=require('fs'),sharp=require('sharp')
sharp.cache(false);sharp.concurrency(1)
const {layer,integral}=Function(fs.readFileSync('train/fixedgrid.js','utf8')+';return {layer,integral}')()
const dir=process.env.T5,pdir=process.env.PEOPLE_ROOT||'/tmp/peopledata',src=process.env.T6
const key=process.argv[2],U=15,V=21
const load=p=>JSON.parse(fs.readFileSync(p))
let rows=key==='crowd'?load(pdir+'/set.json').filter((r,i)=>i%10&&i%25!==1):load(pdir+'/'+key+'.json')
const gt=box=>[box.x,box.y,box.w,box.h]
let seed=975001
const rng=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296
const dest=dir+'/part-'+key
const maps=new Map()
if(key!=='train8nc')for(let j=0;j<3;j++){
 const path=src+'/'+key+'-'+j
 const raw=fs.readFileSync(path+'.raw')
 fs.readFileSync(path+'.jsonl','utf8').trim().split('\n').forEach((z,i)=>{
  let r=JSON.parse(z),data=[]
  for(let k=0;k<r.count;k++){
   const p=4*((i*350+k)*18)
   const x=raw.readFloatLE(p),y=raw.readFloatLE(p+4),a=raw.readFloatLE(p+20)
   if(data.every(([u,v,s])=>Math.abs(x-u)>a*.23||Math.abs(y-v)>a*.35||Math.abs(Math.log(s/a))>.4))data.push([x,y,a])
   if(data.length>=4)break
  }
  maps.set(r.id,data)
 })
}
const fd=fs.openSync(dest+'.bin','w'),meta=[]
;(async()=>{
 for(let r=0;r<rows.length;r++){
  const row=rows[r],{data:p,info:{width:w,height:h}}=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const f=integral(p,w,h)
  function cut(cx,cy,s,type){
   const ox=cx/s+3-U/2,oy=cy/s+2-V/2
   const {m}=layer(f,w,h,s,p,ox,oy,U,V)
   fs.writeSync(fd,m)
   const toB=g=>[(g.x+g.w/2)/s+3-ox,(g.y+g.h/2)/s+2-oy,g.w/s,g.h/s]
   meta.push([r,U,V,s,ox,oy,row.gt.map(toB),(row.ignore||[]).map(toB),type])
  }
  for(let g of row.gt){
   for(let j=0;j<(key==='crowd'||key==='train7nc'?2:3);j++){
    const s=g.h/12*Math.exp((rng()-.5)*[.29,.54,.94][j])
    cut(g.x+g.w/2+(rng()-.5)*s*5,g.y+g.h/2+(rng()-.5)*s*5,s,0)
   }
  }
  for(let j=0;j<(key==='neg6'||key==='train8nc'?3:2);j++){
    const s=6*Math.exp(rng()*Math.log(h/70))
    cut(w*rng(),s*5.8+(h-s*11.6)*rng(),s,1)
  }
  for(let [x,y,anchor]of (maps.get(row.id)||[]).slice(0,key==='neg6'?4:2)){
    const s=anchor/12
    cut(x+(rng()-.5)*4*s,y+(rng()-.5)*4*s,s*Math.exp((rng()-.5)*.16),2)
  }
 }
 fs.closeSync(fd);fs.writeFileSync(dest+'.json',JSON.stringify(meta))
 console.log(key,rows.length,meta.length)
})()
