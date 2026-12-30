const fs=require('fs'),sharp=require('sharp')
const {layer,integral}=Function(fs.readFileSync('train/fixedgrid.js','utf8')+';return {layer,integral}')()
const dir=process.env.T5||'/mnt/t5',pdir=process.env.PEOPLE_ROOT||'/tmp/peopledata',ped=process.env.WORK||'/tmp/ped',t=process.env.TEACH||'/tmp/teach'
const key=process.argv[2],part=+process.argv[3]||0,n=+process.argv[4]||1
const read=f=>JSON.parse(fs.readFileSync(f+'.json'))
const train=['train7nc','train6','train5','crowd','neg6'].includes(key)
let rows=key==='crowd'?[...read(pdir+'/set').filter((r,i)=>i%10&&i%25!==1),...read(ped+'/set').filter(r=>r.split==='train'),...read(ped+'/extra')]:['train7nc','dev4','train5','dev5','bgdev6','train6','neg6'].includes(key)?read(pdir+'/'+key):read(t+'/eval/'+key)
let seed=81207+part
const rng=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296
const dest=dir+'/dense'+key+'-'+part
const maps=new Map()
if(train&&key!=='train7nc')for(let j=0;j<3;j++){
 let path=(process.env.T6||'/mnt/t6')+'/'+key+'-'+j
 let raw=fs.readFileSync(path+'.raw')
 fs.readFileSync(path+'.jsonl','utf8').trim().split('\n').forEach((z,i)=>{
  let r=JSON.parse(z),data=[]
  for(let k=0;k<r.count;k++)data.push(Array.from({length:6},(_,t)=>raw.readFloatLE(4*((i*350+k)*18+t))))
  maps.set(r.id,data)
 })
}
const fd=fs.openSync(dest+'.bin','w'),meta=[]
;(async()=>{
 for(let r=part;r<rows.length;r+=n){
  const row=rows[r],{data:p,info:{width:w,height:h}}=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const f=integral(p,w,h)
  function save(z,ox=0,oy=0){
   const {U,V,m,s}=z
   fs.writeSync(fd,m)
   const toB=g=>[(g.x+g.w/2)/s+3-ox,(g.y+g.h/2)/s+2-oy,g.w/s,g.h/s]
   meta.push([r,U,V,s,ox,oy,row.gt.map(toB),(row.ignore||[]).map(toB)])
  }
  if(train){
   const U=19,V=25
   function cut(cx,cy,s){
    const x=cx/s+3-U/2,y=cy/s+2-V/2
    save(layer(f,w,h,s,p,x,y,U,V),x,y)
   }
   for(let g of row.gt){
    for(let j=0;j<(['crowd','train7nc'].includes(key)?2:4);j++){
     const s=g.h/12*Math.exp((rng()-.5)*(j%3===0?.38:j%3===1?.68:1.14))
     cut(g.x+g.w/2+(rng()-.5)*s*8,g.y+g.h/2+(rng()-.5)*s*8,s)
    }
   }
   for(let j=0;j<(['neg6','train7nc'].includes(key)?2:3);j++){
    const s=6*Math.exp(rng()*Math.log(h/70))
    cut(w*rng(),s*5.8+(h-s*11.6)*rng(),s)
   }
   const used=[]
   for(let [x,y,w,h,logit,anchor]of maps.get(row.id)||[]){
    const s=anchor/12
    if(used.some(a=>Math.abs(x-a[0])<s*3&&Math.abs(y-a[1])<s*5&&Math.abs(Math.log(anchor/a[2]))<.4))continue
    cut(x+(rng()-.5)*5*s,y+(rng()-.5)*5*s,s*Math.exp((rng()-.5)*.12))
    used.push([x,y,anchor])
    if(used.length>=(key==='neg6'?4:2))break
   }
  }else for(let s=72/12;s<h/9.6;s*=1.18)save(layer(f,w,h,s,p))
  if((r-part)%(100*n)===0)console.log(key,r,meta.length)
 }
 fs.closeSync(fd);fs.writeFileSync(dest+'.json',JSON.stringify(meta))
})()
