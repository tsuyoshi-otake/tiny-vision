const fs=require('fs'),sharp=require('sharp')
const {layer,integral}=Function(fs.readFileSync('person/grid.js','utf8')+';return {layer,integral}')()
const dir=process.env.T5||'/mnt/t5',pdir=process.env.PEOPLE_ROOT||'/tmp/peopledata',ped=process.env.WORK||'/tmp/ped',t=process.env.TEACH||'/tmp/teach'
const key=process.argv[2],part=+process.argv[3]||0,n=+process.argv[4]||1
const read=f=>JSON.parse(fs.readFileSync(f+'.json'))
const train=key==='crowd'||key==='train5'
let rows=key==='crowd'?[...read(pdir+'/set').filter((r,i)=>i%10&&i%25!==1),...read(ped+'/set').filter(r=>r.split==='train'),...read(ped+'/extra')]:['dev4','train5','dev5','bgdev6'].includes(key)?read(pdir+'/'+key):read(t+'/eval/'+key)
let seed=81207+part
const rng=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296
const dest=dir+'/'+key+'-'+part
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
    for(let j=0;j<(key==='train5'?6:3);j++){
     const s=g.h/12*Math.exp((rng()-.5)*(j%3===0?.38:j%3===1?.68:1.14))
     cut(g.x+g.w/2+(rng()-.5)*s*8,g.y+g.h/2+(rng()-.5)*s*8,s)
    }
   }
   for(let j=0;j<(key==='train5'?6:5);j++){
    const s=6*Math.exp(rng()*Math.log(h/70))
    cut(w*rng(),s*5.8+(h-s*11.6)*rng(),s)
   }
  }else for(let s=72/12;s<h/9.6;s*=1.18)save(layer(f,w,h,s,p))
  if((r-part)%(100*n)===0)console.log(key,r,meta.length)
 }
 fs.closeSync(fd);fs.writeFileSync(dest+'.json',JSON.stringify(meta))
})()
