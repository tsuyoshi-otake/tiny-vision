// Default v25 timing ends at detected boxes. Use --boxes v24 v25 for a
// like-for-like comparison. Earlier models keep their original full-screen
// foreground mask benchmark unless --boxes is selected.
const fs = require('node:fs'), assert = require('node:assert/strict')
const dat = process.env.RGBA || '/tmp/t8/rgba'
const text = file => fs.readFileSync(file, 'utf8')
const base = (process.env.TEACH || '/tmp/teach') + '/eval/'
const records = JSON.parse(text(base+'val8.json'))
const args=process.argv.slice(2),load=require('../eval/model.cjs')
const tags=args.filter(tag=>tag!=='--boxes')
for (const tag of tags.length?tags:['v25']) {
  const sample = JSON.parse(text('results/' + tag + '-val8.json')).rows
  const net = load(tag), {source,options} = load.preset(tag)
  const detectorOnly=['v13','v14','v15','v16','v17','v18','v19','v20','v21','v22','v23','v24','v25'].includes(source)
  const boxesOnly=detectorOnly||args.includes('--boxes')
  const runOptions=detectorOnly?options:{...options,masks:!boxesOnly}
  function infer(p,w,h) {
    const boxes = net.run(p,w,h,runOptions)
    if(boxesOnly)return {boxes}
    const mask = new Uint8Array(w*h)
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
    if(boxesOnly) {
      assert.ok(boxes.every(b=>!('mask' in b)))
      continue
    }
    const gt=fs.readFileSync(base+r.key+'.raw')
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
  metrics.endpoint=boxesOnly?'boxes':'foreground-mask'
  const suffix=source==='v25'?'-boxes-v25.json':source==='v24'?'-boxes-v24.json':source==='v23'?'-boxes-v23.json':source==='v22'?'-boxes-v22.json':source==='v21'?'-boxes-v21.json':source==='v20'?'-boxes-v20.json':source==='v19'?'-boxes-v19.json':source==='v18'?'-boxes-v18.json':source==='v17'?'-boxes-v17.json':source==='v16'?'-boxes-v16.json':source==='v15'?'-boxes-v15.json':source==='v14'?'-boxes-v14.json':boxesOnly?'-boxes-v13.json':'-full-v11.json'
  fs.writeFileSync('results/'+tag+suffix,JSON.stringify({metrics,rows}))
  console.log(metrics)
}
