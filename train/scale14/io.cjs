'use strict'
// Input tensors are the float32 .npy arrays emitted by raw.py and passes.py.
// Coordinates for these files use the original scale order from grids.cjs.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=path.resolve(__dirname,'../..'),dir=process.env.PEOPLE_ROOT
const sharp=require('sharp')
sharp.cache(false);sharp.concurrency(1)
const source=file=>fs.readFileSync(path.join(root,file),'utf8')
const src=source('release/tiny-vision-5k-v13.js')+'\n'+source('person/head.js')+source('person/peaks.js')
const api=Function('module',src+';return {TinyVision,iou,scalePeaks,peakVector,headPatch,headLikelihood}')()
const net=new api.TinyVision(fs.readFileSync(path.join(root,'release/vision-5k-v13.bin')))
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'))
function scan(r,tag,maxAspect=1.35){
 const name=(tag==='orig'?'raw':'raw_'+tag)+'/'+r.id+'.npy'
 const a=fs.readFileSync(name)
 assert.equal(a[6],1)
 const p=10+a.readUInt16LE(8)
 assert(a.toString('ascii',10,p).includes("'<f4'")&&(a.length-p)%96===0)
 const f=new Float32Array(a.buffer.slice(a.byteOffset+p,a.byteOffset+a.length))
 const {grids}=JSON.parse(fs.readFileSync('grids/'+r.id+'.json'))
 const out=[]
 for(let i=0;i<f.length;i+=24){
  const j=f[i],s=grids[j][0]
  const x=s*(f[i+1]+1.5+f[i+4]),y=s*(f[i+2]+5.5+1.5*f[i+5])
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,f[i+7]))/4)
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(maxAspect,f[i+6]))/2.25)
  const z=new Float32Array(12)
  for(let k=0;k<8;k++){
   z[k]=(f[i+8+k]+f[i+16+k])*.5
   if(k<4)z[k+8]=Math.abs(f[i+8+k]-f[i+16+k])*.5
  }
  out.push({x:x-w*.5,y:y-h*.5,w,h,score:f[i+3],s,f:z})
 }
 return out
}
module.exports={api,net,scan,sharp,read,dir}
