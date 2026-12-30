// Frozen v8 / v9 comparison. Run corpus/check9.py --verify before freezing.
// The model receives a copy of the decoded pixels, dimensions, and no labels.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const {createHash, randomUUID} = require('node:crypto')
const {gzipSync, gunzipSync} = require('node:zlib')
const sharp = require('sharp')
const hash = data => createHash('sha256').update(data).digest('hex')
const read = fs.readFileSync
const json = value => JSON.stringify(value) + '\n'
const sets = {check9:300, bgtest9:150}
const tags = ['v8', 'v9']
const seed = 0x902026
const repetitions = 10000

// A single atomic publication per checkpoint, even when multiple workers start
// simultaneously. Partial writes never become the canonical checkpoint.
function publish(file, data) {
  const tmp = file + '.' + randomUUID() + '.tmp'
  try {
    fs.writeFileSync(tmp, data, {flag:'wx'})
    try { fs.linkSync(tmp, file) }
    catch (e) {
      if (e.code !== 'EEXIST') throw e
      if (!read(file).equals(Buffer.from(data))) throw Error('Frozen file differs: ' + file)
    }
  } finally { fs.rmSync(tmp, {force:true}) }
}

// Identical arithmetic and tie handling to grid.js and eval/run.cjs.
// Boxes stay in decreasing detector priority, without reordering or clipping.
function iou([x,y,w,h], [u,v,a,b]) {
  const area = Math.max(0, Math.min(x+w,u+a) - Math.max(x,u)) *
               Math.max(0, Math.min(y+h,v+b) - Math.max(y,v))
  return area / (w*h + a*b - area || 1)
}
function match({gt, ignore}, boxes) {
  const used = new Set()
  let fp = 0, ignored = 0
  for (const b of boxes) {
    assert(b.length === 5 && b.every(Number.isFinite) && b[2] > 0 && b[3] > 0)
    let best = -1, high = .5
    gt.forEach((g, i) => {
      if (used.has(i)) return
      const overlap = iou(g, b)
      if (overlap >= high) { best = i; high = overlap }
    })
    if (best >= 0) used.add(best)
    else if (ignore.some(g => iou(b, g) >= .5)) ignored++
    else fp++
  }
  return {tp:used.size, fp, ignored, n:gt.length}
}
function metrics(rows) {
  const sum = key => rows.reduce((n,r) => n + r[key], 0)
  const n = sum('n'), tp = sum('tp'), fp = sum('fp'), ignored = sum('ignored')
  return {images:rows.length, n, tp, fp, fn:n-tp, ignored, all:tp+fp+ignored,
    precision:tp+fp ? tp/(tp+fp) : 0, recall:tp/n, F1:2*tp/(n+tp+fp)}
}
function bootstrap(pairs) {
  // Resample whole photos with replacement. Both models see the same indices.
  const a = [], b = [], delta = []
  let state = seed
  for (let rep=0; rep<repetitions; rep++) {
    let n=0, t0=0, t1=0, p0=0, p1=0
    for (let i=0; i<pairs.length; i++) {
      state ^= state << 13; state ^= state >>> 17; state ^= state << 5
      const [x,y] = pairs[Math.floor((state>>>0) / 2**32 * pairs.length)]
      n+=x.n; t0+=x.tp; p0+=x.fp; t1+=y.tp; p1+=y.fp
    }
    const f0=2*t0/(n+t0+p0), f1=2*t1/(n+t1+p1)
    a.push(f0); b.push(f1); delta.push(f1-f0)
  }
  function interval(v) {
    v.sort((x,y) => x-y)
    return [v[Math.floor(.025*repetitions)], v[Math.ceil(.975*repetitions)-1]]
  }
  return {repetitions, seed, v8:interval(a), v9:interval(b), delta:interval(delta)}
}
function summarize(rows, predictions) {
  const cases = [], bg = []
  for (const [i,row] of rows.entries()) {
    const p = predictions[i]
    assert.equal(p.id, row.id)
    const scores = tags.map(tag => match(row, p[tag]))
    if (row.set === 'check9') cases.push(scores)
    else bg.push(scores)
  }
  const check9 = {}, bgtest9 = {}
  tags.forEach((tag, j) => {
    check9[tag] = metrics(cases.map(pair => pair[j]))
    const counts = bg.map(pair => pair[j].fp)
    bgtest9[tag] = {images:bg.length, positive:counts.filter(Boolean).length,
                    boxes:counts.reduce((a,b) => a+b,0)}
  })
  return {check9, bgtest9, deltaF1:check9.v9.F1-check9.v8.F1, paired95:bootstrap(cases)}
}

function dataset(root) {
  const rows = [], ids = new Set(), hashes = new Set()
  const rect = ({x,y,w,h}) => {
    assert([x,y,w,h].every(Number.isFinite) && w >= 0 && h >= 0)
    return [x,y,w,h]
  }
  for (const [set, count] of Object.entries(sets)) {
    const records = JSON.parse(read(path.join(root, set+'.json')))
    assert.equal(records.length, count)
    for (const r of records) {
      const {id, width, height, sha256, file} = r
      assert(Number.isSafeInteger(id) && !ids.has(id))
      assert(/^[0-9a-f]{64}$/.test(sha256) && !hashes.has(sha256))
      ids.add(id); hashes.add(sha256)
      const gt=r.gt.map(rect), ignore=r.ignore.map(rect)
      assert(set === 'check9' ? gt.length>0 : gt.length===0 && ignore.length===0)
      rows.push({set,id,width,height,sha256,gt,ignore,file})
    }
  }
  return rows
}
function checkedJpeg(row) {
  const jpeg = read(row.file)
  assert.equal(hash(jpeg), row.sha256, 'JPEG changed: ' + row.id)
  return jpeg
}
function modelInfo([a,b,c,d]) {
  const entries = [[a,b], [c,d]].map(([script, weights]) => {
    const bytes = read(weights)
    assert(bytes.length > 772 && bytes.length <= 3070, 'Model size outside budget')
    return {script:path.resolve(script), bytes, info:{
      code:hash(read(script)), weights:hash(bytes), size:bytes.length}}
  })
  assert.equal(entries[0].bytes.length,3026,'Expected v8')
  assert(entries[0].bytes.subarray(-772).equals(entries[1].bytes.subarray(-772)),
         'Mask, car or portrait weights changed')
  return entries
}
function instantiate(models) {
  return models.map(({script, bytes, info}) => {
    const Model = require(script)
    assert.equal(hash(read(script)),info.code)
    const model = new Model(bytes)
    for (const member of ['person','mask','car','portrait','tracker']) assert(model[member])
    return model
  })
}
async function infer(row, jpeg, models) {
  const {data,info} = await sharp(jpeg).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert.equal(info.width,row.width); assert.equal(info.height,row.height); assert.equal(info.channels,4)
  const record = {id:row.id}
  models.forEach((model,j) => {
    model.reset()
    const boxes = model.run(Buffer.from(data), info.width, info.height, {masks:false})
    record[tags[j]] = boxes.map(({label,x,y,w,h,score}) => {
      assert.equal(label, 'person')
      assert([x,y,w,h,score].every(Number.isFinite) && w>0 && h>0)
      return [x,y,w,h,score]
    })
  })
  return record
}
function options(argv) {
  let mode='run', out, paths, part=0, parts=1
  while (argv.length) {
    const opt=argv.shift()
    if (opt==='--models') paths=argv.splice(0,4)
    else if (opt==='--out') out=argv.shift()
    else if (opt==='--part') part=Number(argv.shift())
    else if (opt==='--parts') parts=Number(argv.shift())
    else if (['--freeze','--aggregate','--audit'].includes(opt) && mode==='run') mode=opt.slice(2)
    else throw Error('Unexpected option: '+opt)
  }
  assert(out && paths?.length===4, 'Supply --models V8_JS V8_BIN V9_JS V9_BIN --out DIR')
  assert(Number.isInteger(parts) && parts>0 && parts<=450 && Number.isInteger(part) && part>=0 && part<parts)
  return {mode,out,paths,part,parts}
}
async function main({mode,out,paths,part,parts}) {
  sharp.cache(false); sharp.concurrency(1)
  const models = modelInfo(paths)
  const rows = dataset(process.env.PEOPLE_ROOT || '/tmp/peopledata')
  const manifest = {format:1, evaluator:hash(read(__filename)), v8:models[0].info, v9:models[1].info,
    dataset:hash(json(rows.map(({file,...rest}) => rest))), sets, seed, repetitions}
  const freeze = path.join(out,'freeze.json'), key=hash(json(manifest))
  const dir=path.join(out,'checkpoints')
  const packed=path.join(out,'predictions.json.gz'), final=path.join(out,'summary.json')
  if (mode==='freeze' || mode==='run') {
    fs.mkdirSync(dir,{recursive:true})
    if (mode==='freeze' || !fs.existsSync(freeze)) rows.forEach(checkedJpeg)
    publish(freeze, json(manifest))
  }
  assert.equal(hash(read(freeze)),key,'Frozen metadata, models or harness changed')
  if (mode==='freeze') { console.log('Frozen SHA256',key); return }
  if (mode==='audit') {
    const data=read(packed), {freezeSha256,predictions}=JSON.parse(gunzipSync(data))
    assert.equal(freezeSha256,key); assert.equal(predictions.length,rows.length)
    const report={freezeSha256:key, predictionsSha256:hash(data), ...summarize(rows,predictions)}
    assert.equal(read(final,'utf8'),json(report),'Summary does not reproduce')
    console.log('Verified saved scores',report)
    return
  }
  const nets=mode==='run' && instantiate(models)
  const predictions=[]
  for (let i=mode==='run'?part:0; i<rows.length; i+=mode==='run'?parts:1) {
    const row=rows[i], jpeg=checkedJpeg(row), file=path.join(dir,i+'.json')
    if (!fs.existsSync(file)) {
      if (!nets) throw Error('Missing image pair at index '+i)
      const pred=await infer(row,jpeg,nets)
      publish(file,json({key, pred, digest:hash(json(pred))}))
    }
    const item=JSON.parse(read(file))
    assert.equal(item.key,key); assert.equal(item.pred.id,row.id)
    assert.equal(item.digest,hash(json(item.pred)))
    if (!nets) predictions.push(item.pred)
    else if ((i-part)/parts%20===0) {
      global.gc?.()
      console.log('Worker',part,'of',parts,'at index',i)
    }
  }
  if (nets) { console.log('Worker',part,'finished'); return }
  assert.equal(predictions.length,rows.length)
  const data = gzipSync(json({freezeSha256:key,predictions}),{level:9})
  const report={freezeSha256:key,predictionsSha256:hash(data), ...summarize(rows,predictions)}
  publish(packed,data); publish(final,json(report))
  console.log(JSON.stringify(report,null,2))
}
if (require.main === module) main(options(process.argv.slice(2))).catch(e => {console.error(e);process.exitCode=1})
module.exports={match,bootstrap,summarize,infer,modelInfo,instantiate,options,main}
