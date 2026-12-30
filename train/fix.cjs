// Correct chroma and relative coordinates on the 19x25 training patches, in global image coordinates.
const fs=require('fs'),sharp=require('sharp')
const src=process.env.T5||'/mnt/t5',out=process.env.FIXED||'/mnt/t7/fixed',pdir=process.env.PEOPLE_ROOT||'/tmp/peopledata',ped=process.env.WORK||'/tmp/ped'
fs.mkdirSync(out,{recursive:true})
sharp.concurrency(1);sharp.cache(false)
const read=f=>JSON.parse(fs.readFileSync(f+'.json'))
const r=(z,max)=>Math.max(0,Math.min(max-1,Math.round(z)))
const clip=x=>Math.min(255,Math.max(0,Math.round(x)))
async function fix(key){
 let rows=key==='crowd'?[...read(pdir+'/set').filter((r,i)=>i%10&&i%25!==1),...read(ped+'/set').filter(r=>r.split==='train'),...read(ped+'/extra')]:read(pdir+'/'+key)
 const k='/dense'+key+'-0'
 const meta=read(src+k)
 const from=fs.openSync(src+k+'.bin'),to=fs.openSync(out+k+'.bin','w')
 const m=Buffer.alloc(19*25*15)
 let cur=-1,p,w,h
 for(let [i,U,V,s,ox,oy] of meta){
  if(i!==cur){
   const frame=await sharp(rows[i].file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   p=frame.data;w=frame.info.width;h=frame.info.height;cur=i
  }
  if(fs.readSync(from,m)!==m.length)throw Error('bad file')
  for(let y=0,t=0;y<V;y++)for(let x=0;x<U;x++,t+=15){
   const px=(x-2.5+ox)*s,py=(y-1.5+oy)*s
   const j=4*(r(py,h)*w+r(px,w))
   m[t+10]=clip(128+(p[j]-p[j+2])*1.4)
   m[t+11]=clip(128+(2*p[j+1]-p[j]-p[j+2])*1.2)
   m[t+13]=clip(64+128*py/h)
   m[t+14]=clip(350*Math.abs(px/w-.5))
  }
  fs.writeSync(to,m)
 }
 fs.closeSync(to);fs.closeSync(from);fs.copyFileSync(src+k+'.lab',out+k+'.lab')
 console.log(key,meta.length)
}
;(async()=>{for(let k of ['crowd','train5','train6','neg6'])await fix(k)})()
