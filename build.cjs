const fs=require('fs'),f=p=>fs.readFileSync(p),s=p=>f(p).toString(),b=p=>f(p).toString('base64')
const detector=['grid','simd','network','compress','post','patchrank','refine','rerank','vote','peer','fuse','detect'].map(n=>s('person/'+n+'.js')).join('')
fs.writeFileSync('person/detector.js',detector)
const code=['person/detector.js','mask/mask.js','car/car.js','portrait/portrait.js','track/track.js','runtime.js'].map(s).join('\n')
const model=Buffer.concat(['person/detector.bin','mask/mask.bin','car/car.bin','portrait/portrait.bin'].map(f))
const ref=f('ref/vision-3k-v7.bin')
if(model.length>3070||!model.subarray(-772).equals(ref.subarray(-772)))throw Error('model size or component mismatch')
fs.mkdirSync('release',{recursive:true})
fs.writeFileSync('release/tiny-vision-3k-v8.js',code)
fs.writeFileSync('release/vision-3k-v8.bin',model)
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
 const marks=JSON.parse(s('scenes.json'))
 scenes=[['交差点','street',true],['03:31','331',true],['03:39','339',true],['05:28','528',true],['12:21','1221',true],['14:16','1416',true],['06:52','652',false],['10:00','1000',false]].map(([name,key,train])=>({name,key,train,img:'data:image/webp;base64,'+b(key==='street'?'street.webp':'scenes/'+key+'.webp'),gt:key==='street'?JSON.parse(s('labels.json')):marks[key]}))
}
const metrics={}
for(let set of ['check8','val8','penn','shibuya'])metrics[set]=['v7','v8'].map(n=>JSON.parse(s('results/'+n+'-'+set+'.json')).metrics)
let gallery=null
if(pages){
 gallery=JSON.parse(s('samples/yolo.json'))
 for(const r of scenes.filter(x=>!x.video)){
   const hash=require('node:crypto').createHash('sha256').update(f(r.img)).digest('hex')
   if(hash!==gallery[r.key]?.source)throw Error('Run bench/gallery.py with the ONNX path and --pages')
 }
}else if(scenes.length&&fs.existsSync('scenes/yolo.json')){
 gallery=JSON.parse(s('scenes/yolo.json'))
 for(const entry of scenes){
   const hash=require('node:crypto').createHash('sha256').update(Buffer.from(entry.img.split(',')[1],'base64')).digest('hex')
   if(hash!==gallery[entry.key]?.source)throw Error('Shibuya image changed. Recreate YOLO overlays with bench/gallery.py')
 }
}
const timing=['v8-full','yolo11-timing'].map(n=>JSON.parse(s('results/'+n+'.json')).metrics.median_ms)
const data={pages,gallery,timing,other:JSON.parse(s('results/yolo11-val8.json')).metrics,bg:['v7','v8','strict'].map(k=>JSON.parse(s('results/'+k+'-bgtest8.json')).metrics),model:model.toString('base64'),before:ref.subarray(0,-276).toString('base64'),scenes,metrics,strict:JSON.parse(s('results/strict-check8.json')).metrics}
const old='const V1=(()=>{'+s('ref/detector.js')+'\n'+s('mask/mask.js')+';return {BodyDetector,HumanMask}})();'
const [gained,lost,bothMissed]=s('results/paired.csv').split('\n')[1].trim().split(',').slice(-3)
const changes='v8だけが検出したのは'+gained+'人、v7だけが検出したのは'+lost+'人です。両方で見逃したのは'+bothMissed+'人です。'
const page=s('demo/index.html').replace('{{paired}}',changes).replace('/*CSS*/',()=>s('demo/style.css')).replace('/*ENGINE*/',()=>code+'\n'+old).replace('/*CODE*/',()=>'const bundle='+JSON.stringify(data)+';\n'+s('demo/app.js'))
fs.writeFileSync(pages?'public/index.html':'release/tiny-vision-3k-v8.html',page)
console.log('HTML',Buffer.byteLength(page))
if(process.argv.includes('--v9')||process.argv.includes('--v10')){
 if(!pages&&!process.argv.includes('--blank'))throw Error('Use --pages or --blank for the experimental demo')
 require('./train/export9.cjs')
 require('./demo/version9.cjs')({pages,scenes,gallery})
}
if(process.argv.includes('--v10')){
 require('./train/export10.cjs')
 require('./demo/version10.cjs')({pages,scenes,gallery})
}
