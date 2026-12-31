const fs=require('fs'),sharp=require('sharp')
sharp.cache(false);sharp.concurrency(1)
const v5=process.env.POST_ROOT||process.cwd()
const t=process.env.T6||'/mnt/t6'
// These sources look for a WebAssembly copy of the pixels. There is none here.
const none='const rasterOf=()=>null;'
const {cluster,appearance,iou}=Function(none+fs.readFileSync(v5+'/person/grid.js','utf8')+'\n'+fs.readFileSync(v5+'/person/post.js','utf8')+';return {cluster,appearance,iou}')()
const patchVector=Function(none+fs.readFileSync(v5+'/person/patchrank.js','utf8').split('class PatchHead')[0]+';return patchVector')()
const max=(b,a)=>a.reduce((s,g)=>Math.max(s,iou(b,g)),0)
async function build(name){
 const fname=t+'/'+name,pth=(process.env.POST_FEATURES||t)+'/'+name+'.feat'
 const rows=fs.readFileSync(fname+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
 const raw=fs.openSync(fname+'.raw','r'),buf=Buffer.alloc(350*18*4),z=new Float32Array(buf.buffer,buf.byteOffset,350*18)
 const fd=fs.openSync(pth,'w'),hp=fs.openSync(pth.replace('.feat','.vec'),'w')
 for(let i=0;i<rows.length;i++){
  const r=rows[i]
  fs.readSync(raw,buf,0,buf.byteLength,i*buf.byteLength)
  const boxes=[]
  for(let j=0;j<r.count*18;j+=18){
   const w=z[j+2],h=z[j+3]
   boxes.push({x:z[j]-.5*w,y:z[j+1]-.5*h,w,h,score:z[j+4],s:z[j+5]/12,f:z.subarray(j+6,j+18)})
  }
  const a=cluster(boxes,r.width,r.height)
  const pix=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  for(let b of a){
   const feat=appearance(b,pix,r.width,r.height)
   if(feat.length!==108||feat.some(q=>!Number.isFinite(q)))throw Error('bad '+feat.length+' '+feat)
   const out=new Float32Array([i,b.score,max(b,r.gt),max(b,r.ignore),b.x,b.y,b.w,b.h,...feat,0,0,0,0])
   fs.writeSync(fd,Buffer.from(out.buffer))
   fs.writeSync(hp,Buffer.from(patchVector(pix,r.width,r.height,b).buffer))
  }
 }
 fs.closeSync(hp);fs.closeSync(fd);fs.closeSync(raw)
 console.log(name,rows.length)
}
;(async()=>{let keys=process.argv.slice(2)
 if(!keys.length)keys=['train5','crowd','train6','neg6'].flatMap(k=>[0,1,2].map(i=>k+'-'+i)).concat(['dev4-0','dev-0','dev5-0','bgdev6-0'])
 for(let key of keys)await build(key)})()
