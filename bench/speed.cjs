const fs=require('fs'),Tiny=require('../release/tiny-vision-3k-v8.js')
const dat=process.env.RGBA||'/tmp/t8/rgba',assert=require('node:assert/strict')
const records=JSON.parse(fs.readFileSync((process.env.TEACH||'/tmp/teach')+'/eval/val8.json'))
const net=new Tiny(fs.readFileSync('release/vision-3k-v8.bin'))
const expected=JSON.parse(fs.readFileSync('results/v8-val8.json')).rows,rows=[]
for(const [i,r] of records.slice(0,30).entries()){
 const p=fs.readFileSync(dat+'/'+r.key+'.rgba')
 const run=()=>net.run(p,r.width,r.height,{masks:true})
 if(!i)for(let j=0;j<3;j++)run()
 const t=performance.now(),out=run()
 rows.push({key:r.key,ms:performance.now()-t})
 assert.equal(expected[i].key,r.key)
 assert.deepEqual(out.map(b=>[b.x,b.y,b.w,b.h,b.score]),expected[i].boxes)
}
const v=rows.map(r=>r.ms).sort((a,b)=>a-b),med=q=>{const z=(v.length-1)*q,i=Math.floor(z);return v[i]+(v[i+1]-v[i])*(z-i)}
const metrics={images:v.length,warmup:3,mean_ms:v.reduce((a,b)=>a+b)/v.length,median_ms:med(.5),p95_ms:med(.95),node:process.version,simd:!!net.person.net.wasm}
fs.writeFileSync('results/v8-timing.json',JSON.stringify({metrics,rows}));console.log(metrics)
