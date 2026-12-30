// Use the same endpoint as the ONNX benchmark: one full-size foreground mask.
const fs = require('node:fs'), assert = require('node:assert/strict')
const dat = process.env.RGBA || '/tmp/t8/rgba'
const text = file => fs.readFileSync(file, 'utf8')
const records = JSON.parse(text((process.env.TEACH || '/tmp/teach') + '/eval/val8.json'))
for (const tag of ['v7','v8']) {
  const sample = JSON.parse(text('results/' + tag + '-val8.json')).rows
  const load = code => Function(code + '\nreturn TinyVision')()
  const T = tag === 'v8' ? require('../release/tiny-vision-3k-v8.js') :
    load(['ref/detector.js','mask/mask.js','car/car.js','portrait/portrait.js','track/track.js','runtime.js'].map(text).join('\n'))
  const net = new T(fs.readFileSync((tag === 'v7' ? 'ref/' : 'release/')+'vision-3k-'+tag+'.bin'))
  function infer(p,w,h) {
    const boxes = net.run(p,w,h,{masks:true}), mask = new Uint8Array(w*h)
    for(const b of boxes) {
      const y1 = Math.max(0,Math.ceil(b.y-.5)), x1 = Math.max(0,Math.ceil(b.x-.5))
      for(let y=y1; y<Math.min(h,b.y+b.h-.5); y++) {
        let line = Math.floor((y+.5-b.y)/b.h*64)*32
        for(let x=x1; x<Math.min(w,b.x+b.w-.5); x++)
          mask[y*w+x] |= b.mask[line+Math.floor((x+.5-b.x)/b.w*32)]
      }
    }
    return {boxes,mask}
  }
  const rows = []
  for(const [i,r] of records.slice(0,30).entries()) {
    const p=fs.readFileSync(dat+'/'+r.key+'.rgba')
    if(!i) for(let n=0;n<3;n++) infer(p,r.width,r.height)
    const t=performance.now()
    const {boxes,mask} = infer(p,r.width,r.height)
    rows.push({key:r.key, ms:performance.now()-t})
    assert.equal(sample[i].key,r.key)
    assert.deepEqual(boxes.map(b=>[b.x,b.y,b.w,b.h,b.score]),sample[i].boxes)
    const gt=fs.readFileSync((process.env.TEACH||'/tmp/teach')+'/eval/'+r.key+'.raw')
    let inter=0,union=0
    for (let k=0;k<mask.length;k++) if (gt[k]!==255) {
      inter += +(gt[k] && mask[k] || 0)
      union += +(!!(mask[k] || gt[k]))
    }
    assert.deepEqual([inter,union],[sample[i].inter,sample[i].union])
  }
  const times=rows.map(x=>x.ms).sort((a,b)=>a-b)
  const pct=q=>{const z=(times.length-1)*q,i=Math.floor(z);return times[i]+(times[i+1]-times[i])*(z-i)}
  const metrics={tag,images:rows.length,warmup:3,median_ms:pct(.5),p95_ms:pct(.95),node:process.version,simd:!!net.person.net.wasm}
  fs.writeFileSync('results/'+tag+'-full.json',JSON.stringify({metrics,rows}))
  console.log(metrics)
}
