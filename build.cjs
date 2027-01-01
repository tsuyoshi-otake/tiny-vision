const fs=require('fs'),f=p=>fs.readFileSync(p),s=p=>f(p).toString(),b=p=>f(p).toString('base64')
// Rebuild kernels.wasm with node person/kernels/build.cjs after a Rust change.
const kernels="const kernelCode='"+b('person/kernels/kernels.wasm')+"'\n"
const detector=kernels+['grid','raster','simd','network','compress','compact25','post','patchrank','vote','peer','fuse','coverage','context','score','detail','detect','head','peaks','vote17','filter20','peers22','overlap24','scale','video-gpu','mix26'].map(n=>s('person/'+n+'.js')).join('')
fs.writeFileSync('person/detector.js',detector)
const code=['person/detector.js','track/track.js','runtime.js'].map(s).join('\n')
// Keep v8's learned parameters. Replace its seven fusion settings and pack
// all new calibration values in the distribution, including the video preset.
const base=f('person/detector.bin')
const mix=Buffer.from([2,40,100,80,185,80,88,30,45,210,40,68,90])
// Horizontal scale, bottom padding, anchor, min visible height, overlap,
// support, cutoff, size gain, pivot, isolated penalty, weak cutoff, padding.
const wide=Buffer.from([65,40,120,25,25,40,140,200,60,60,35,15])
// Crop, two area budgets, four cell sizes, max height, overlap, cost, center.
const far=Buffer.from([61,41,85,50,34,42,55,80,30,55,35])
// Magnified grid, reflected border and cross-view pair support.
const zoom=Buffer.from([68,60,75,95,120,2,120,90,25,20,35,25,50,55])
const border=Buffer.from([55,15,14,28,61,50,16,40,36,26,3,32,25,100,200])
const support=Buffer.from([30,250,65,18,20,45,75,100,45,40,50,35,28])
const score=f('person/score.bin'),detail=f('person/detail.bin')
// View, six grid sizes in twentieths (low then high bytes), candidate
// cutoffs, minimum visible fractions, duplicate threshold and area limit.
const steps=[125,156,196,245,306,382]
const config=Buffer.from([164,200,52,78,...steps.map(x=>x&255),...steps.map(x=>x>>8),220,7,25,46,48,160,32,55,120])
if(score.length!==68||detail.length!==627||config.length!==25)throw Error('Unexpected classifier size')
const v13=Buffer.concat([base.subarray(0,-7),mix,wide,far,zoom,border,support,score,detail,config])
// Reuse the first 2 convolutions. Include all learned scales and
// calibration settings in the size limit, including the video preset.
const alternate=f('person/deltas18.bin'),rank=f('person/rank.bin'),heads=f('person/head.bin')
// First cell, step, overlap, area cap, margin, head gain/floor/cap,
// two video scales, vertical band and minimum visible width and height,
// proposal cap, width limit, second margin, first width limit (hundredths).
// Large people: bonus, onset and slope. Small groups: bonus, height, span, support offset.
const extra=Buffer.from([32,127,36,120,55,20,80,2,42,50,31,69,5,24,15,250,35,135,60,50,3,60,85,40,65])
// Coordinate vote, minimum group size, number of fine levels, margin and feet alignment.
const vote=f('person/vote17.bin'),fine=f('person/far17.bin')
if(vote.length!==1||fine.length!==54)throw Error('Unexpected v17 components')
// Minimum crowd size, B proposal limit, A suppression IoU and score penalty.
const peaks=Buffer.from([3,32,47,40])
const filter=f('person/filter20.bin')
if(filter.length!==147)throw Error('Unexpected verification classifier size')
// In v25 the rank coefficients go straight into the adaptive encoder.
// The 4-byte guard prefix in filter is followed by the three limits and
// the empty-scene margin. The video preset and overlap limits are included.
const expanded=Buffer.concat([
 v13,alternate,rank,heads,extra,vote,Buffer.from([2,4,44,65]),fine,peaks,filter,
 Buffer.from([75,100,30,40]),f('person/peers22.bin'),Buffer.from([2,35,2,3,20]),f('person/overlap24.bin')
])
const prefix=require('./pack25.cjs')(expanded)
if(prefix.length!==4805||expanded.length!==5334||alternate.length!==1156||rank.length!==330||heads.length!==372||
   base.length!==2254||v13.length!==3045||
   !base.equals(Buffer.concat([f('person/stage.bin'),f('person/post.bin')])))throw Error('model size or component mismatch')
// Adopt the exact evaluation winner. Keep the historical v25.3 artifacts
// intact: the reference detectors in train/ verify them by digest.
const model=f('train/tail27/vision-mix.bin')
const sha=require('node:crypto').createHash('sha256').update(model).digest('hex')
if(model.length!==5000||!prefix.equals(model.subarray(0,4805))||
   sha!==require('./train/tail27/results/mix-combined.json').settings.sha256)
 throw Error('Expected the evaluated 5,000-byte T27M detector')
fs.mkdirSync('release',{recursive:true})
fs.writeFileSync('release/tiny-vision-5k-v26.1.js',code)
fs.writeFileSync('release/vision-5k-v26.bin',model)
console.log(model.length,Buffer.byteLength(code))
if(process.argv.includes('--core'))process.exit()
const pages=process.argv.includes('--pages')
let scenes=[]
if(pages){
 // Only allow the public manifest. Ignore local photos even if present.
 fs.mkdirSync('public/samples',{recursive:true})
 fs.writeFileSync('public/.nojekyll','')
 scenes=require('./samples/manifest.json').map(r=>({...r,img:'samples/'+r.key+'.webp'}))
 const dir='samples/shibuya/'
 fs.mkdirSync('public/'+dir,{recursive:true})
 const segments=['init.mp4','index.m3u8',...Array.from({length:11},(_,i)=>'view'+String(i).padStart(2,'0')+'.m4s'),...Array.from({length:5},(_,i)=>'alt-0'+i)]
 for(const file of [...scenes.map(r=>r.img),...segments.map(name=>dir+name)]){
   fs.copyFileSync(file,'public/'+file)
 }
}else if(!process.argv.includes('--blank')&&fs.existsSync('street.webp')){
 scenes=[['交差点','street'],['03:31','331'],['03:39','339'],['05:28','528'],['12:21','1221'],['14:16','1416'],['06:52','652'],['10:00','1000']].map(([name,key])=>({name,key,img:'data:image/webp;base64,'+b(key==='street'?'street.webp':'scenes/'+key+'.webp')}))
}
const data={pages,model:model.toString('base64'),scenes}
const page=s('demo/index.html')
 .replaceAll('{{bytes}}',model.length.toLocaleString('en-US'))
 .replace('<!--MODEL_BYTES-->',()=>require('./model-bytes.cjs').describe(model).html)
 .replace('/*CSS*/',()=>s('demo/style.css'))
 .replace('/*ENGINE*/',()=>code)
 .replace('/*CODE*/',()=>'const bundle='+JSON.stringify(data)+';\n'+['motion','playback','still','app'].map(name=>s('demo/'+name+'.js')).join('\n'))
fs.writeFileSync(pages?'public/index.html':'release/tiny-vision-5k-v26.1.html',page)
console.log('HTML',Buffer.byteLength(page))
