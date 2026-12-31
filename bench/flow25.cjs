// Compare both releases including detection, tracking, luma and displayed boxes.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const root=path.resolve(__dirname,'..')
const read=name=>fs.readFileSync(path.join(root,name))
const hash=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const releases=['24.1','25']
const names=['24','25']
const html=releases.map(v=>'release/tiny-vision-5k-v'+v+'.html')
function body(t,k,end){
 const start=t.indexOf(k),stop=t.indexOf(end,start+1)
 assert(start>=0&&stop>start,k)
 return t.slice(start,stop)
}
function parts(text){
 return [body(text,'class FrameMotion {','\n}')+'\n}',body(text,'class PlaybackOverlay {','\n}')+'\n}',
  body(text,'function sampleLuma(','async function sampleNative(')]
}
const chunks=html.map(name=>parts(read(name).toString()))
const views=chunks.map(([m,p])=>Function(m+'\n'+p+';return PlaybackOverlay')())
const luma=chunks.map(([, ,f])=>Function(f+';return sampleLuma')())
const models=names.map(v=>new (require(path.join(root,'release/tiny-vision-5k-v'+v+'.js')))(read('release/vision-5k-v'+v+'.bin')))
const identity=names.map((v,i)=>({version:releases[i],model:hash(read('release/vision-5k-v'+v+'.bin')),js:hash(read('release/tiny-vision-5k-v'+v+'.js')),logic:chunks[i].map(hash)}))
function verify(){
 for(const [i,file]of html.entries()){
  const t=read(file).toString(),v=names[i]
  assert(t.includes(read('release/tiny-vision-5k-v'+v+'.js').toString()))
  assert(t.includes(read('release/vision-5k-v'+v+'.bin').toString('base64')))
  assert.deepEqual(parts(t).map(hash),identity[i].logic)
 }
}
const {decode,raw,rgba,RGBA,replay,ids}=require('./playback-input.cjs')(read,views,luma)
const median=v=>{const z=v.slice().sort((a,b)=>a-b);return (z[(z.length-1)>>1]+z[z.length>>1])/2}
async function run(){
 const rows=[],ms=[[],[]]
 for(const [n,clip] of ids.entries()){
  await decode(clip,raw,',extractplanes=y')
  await decode(clip,rgba,'*not(mod(n\\,4)),scale=512:288:flags=bilinear,format=rgba')
  const track=[[],[]]
  for(const net of models)net.reset()
  for(let i=0;i<15;i++){
   for(const j of ((n+i)%2?[1,0]:[0,1])){
    const p=rgba.slice(i*RGBA,(i+1)*RGBA)
    const start=performance.now()
    const a=models[j].run(p,512,288,{fast:true,time:i*4/25,extended:false,threshold:.7})
    ms[j].push(performance.now()-start)
    track[j].push(a)
   }
   assert.deepEqual(track[0][i],track[1][i])
  }
  const [a,b]=track.map((t,j)=>replay(j,t,true))
  assert.deepEqual(a,b)
  const row={clip,steps:track[0].length,boxes:track[0].flat().length,tracking:hash(JSON.stringify(track[0])),
   frames:a.gray.length,ticks:a.shown.length,displayed:a.shown.flat().length,display:hash(JSON.stringify(a.shown))}
  rows.push(row)
  console.error(row)
 }
 console.log(JSON.stringify({node:process.version,identity,rows,ms,medians:ms.map(median),paired:median(ms[0].map((x,i)=>ms[1][i]/x))}))
}
verify()
run().catch(e=>{console.error(e);process.exitCode=1})
