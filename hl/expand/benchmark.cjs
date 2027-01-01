// See benchmark.sh. Paired measurements begin on decoded RGBA and end
// when the detector returns final boxes. No scoring, I/O to disk or JPEG
// decoding is timed. The fixed v26.2 comparison uses archived pool timings.
// Only the supplemental spot replay and the fresh split run all three live.
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const {createHash} = require('node:crypto')
const sharp = require('sharp')

const [fixed, fresh7, out, stage, mode] = process.argv.slice(2)
assert(['fixed','fresh','spot'].includes(stage))
assert(!mode || mode === 'verify')
const live = stage !== 'fixed', fresh = stage === 'fresh', spot = stage === 'spot'
const dir = path.join(out, fresh ? 'fresh' : 'fixed')
const bench = path.join(out, 'bench')
const read = fs.readFileSync
const load = file => JSON.parse(read(file))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const sha = file => hash(read(file))
const digest = obj => hash(JSON.stringify(obj))
const models = ['previous','expanded']
const runners = ['v262', ...models]
const fixedPrevious = '582378d827a28702eeb09e10afff332381798b753f16a06a693537eab4efa5cd'
const fixedBase = 'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac'
const ref = load('results/coco26.2.json').settings
const weights = read('release/vision-5k-v26.bin')
const cfg = {
  stage, node:process.version, sharp:sharp.versions.sharp, platform:process.platform,
  arch:process.arch, cpu:os.cpus()[0].model.trim(), repeats:1, workers:8,
  batch:live ? 25 : 50, warmup:'one untimed trial per detector on first frame of batch',
  v262Timing:live ? 'live production pool' : 'archived pool times, separate run',
  script:sha(__filename), pool:sha('photo-pool.cjs'), js:sha('release/tiny-vision-5k-v26.2.js'),
  weights:hash(weights), labels:{}, manifests:{}
}
assert.equal(cfg.js, ref.js[1])
assert.equal(cfg.weights, ref.weights)

function save(file, value) {
  const tmp = file + '.tmp'
  fs.writeFileSync(tmp, JSON.stringify(value)+'\n')
  fs.renameSync(tmp, file)
}

function manifest(folder, name, required) {
  const file = path.join(folder, 'results', name)
  const files = {}
  for (const line of read(file, 'utf8').trim().split(/\r?\n/)) {
    const [expected,key] = line.split(/\s+/)
    assert(key && /^[0-9a-f]{64}$/.test(expected) && !Object.hasOwn(files,key), line)
    const target = path.resolve(folder, key)
    assert.equal(sha(target), expected, target)
    files[key] = expected
  }
  for (const k of required) assert(Object.hasOwn(files,k), 'Missing digest: '+k)
  return {sha256:sha(file), files}
}

function order(i) {
  if (!live) return i%2 ? ['expanded','previous'] : ['previous','expanded']
  const permutations = [[0,1,2],[1,2,0],[2,0,1],[2,1,0],[1,0,2],[0,2,1]]
  return permutations[i%6].map(k => runners[k])
}

const canonical = b => [b.id, b.jpeg, b.rgba, b.w, b.h, b.boxes]
const fileFor = (name,key) => path.join(dir,name,key+'.json')

function cohort() {
  const source = fresh ? fresh7 : 'corpus'
  const imageDir = fresh ? path.join(fresh7,'data') : fixed
  const file = fresh ? path.join(source,'labels.json') : 'results/pose11-boxes.json'
  const labels = load(file)
  cfg.labels[stage] = sha(file)
  if (fresh) assert.equal(cfg.labels[stage], sha('hl/holdout7/labels.json'))
  const rows = []
  for (const split of fresh ? ['fresh'] : ['val8','check8']) {
    const group = fresh ? labels : labels[split]
    const csvFile = path.join(source, split + '.csv')
    const [header, ...csv] = read(csvFile,'utf8').trim().split(/\r?\n/)
    cfg.manifests[split] = sha(csvFile)
    assert.equal(csv.length,group.length)
    if (fresh) {
      assert.equal(header.split(',').at(-1),'group')
      assert.equal(cfg.manifests[split],sha('hl/holdout7/fresh.csv'))
    }
    group.forEach(({id,width,height,gt,ignore}, i) => {
      const fields = csv[i].split(',')
      const [imageId,jpeg] = fields
      const category = fresh ? fields.at(-1) : 'people'
      assert.equal(Number(imageId),id)
      assert.equal(category,fresh && i>=150 ? 'background' : 'people')
      assert(category==='people' ? gt.length>0 : gt.length===0 && ignore.length===0)
      const key = String(id).padStart(12,'0'), jpg = path.join(imageDir,key+'.jpg')
      assert.equal(sha(jpg),jpeg,key)
      const item = {id,key,split,group:category,jpg,jpeg,width,height}
      if (!fresh) {
        const base = load(fileFor('base',key)), old = load(fileFor('round6',key))
        assert.equal(base.id,id)
        assert.equal(base.jpeg,jpeg)
        assert.equal(base.h,height)
        assert.equal(old.id,id)
        item.base = base
        item.prior = old.boxes
      }
      rows.push(item)
    })
  }
  assert.equal(rows.length,fresh ? 200 : 500)
  assert.equal(new Set(rows.map(r => r.id)).size,rows.length)
  if (!fresh) {
    cfg.fixedBase = digest(rows.map(r => canonical(r.base)))
    cfg.fixedPrevious = digest(rows.map(r => [r.id,r.base.rgba,r.prior]))
    assert.equal(cfg.fixedBase,fixedBase)
    assert.equal(cfg.fixedPrevious,fixedPrevious)
  }
  return spot ? rows.slice(0,50) : rows
}

function archivedTimes(items) {
  const file = 'hl/large/results/fixed.json'
  cfg.reference = sha(file)
  assert.equal(cfg.reference,'1b94b6af5a439596e867fcf39e0687ee7eaf3fe0092939095453f6f06c226e9d')
  const {settings,rows,checkpoint} = load(file)
  assert.equal(settings.stage,stage)
  assert.equal(settings.labels,cfg.labels.fixed)
  assert.equal(settings.affinity,'0-7')
  for (const k of ['weights','js','pool']) assert.equal(settings[k],cfg[k])
  cfg.referenceSystem = {node:settings.node,sharp:settings.sharp,cpu:settings.cpu}
  assert.equal(checkpoint,rows.reduce((h,r) => digest([h,r]),digest(settings)))
  assert.equal(rows.length,items.length)
  return rows.map((r,i) => {
    assert.equal(r.i,i)
    assert.equal(r.id,items[i].id)
    assert.equal(r.split,items[i].split)
    assert.equal(r.rgba,items[i].base.rgba)
    assert(Number.isSafeInteger(r.ns.v262) && r.ns.v262>0)
    return r.ns.v262
  })
}

async function decode(item) {
  const {data,info} = await sharp(read(item.jpg)).toColourspace('srgb').ensureAlpha()
    .raw().toBuffer({resolveWithObject:true})
  const {width:w,height:h} = info
  assert.equal(h,item.height)
  if (item.width!==undefined) assert.equal(w,item.width)
  assert.equal(data.length,w*h*4)
  const rgba = hash(data)
  if (item.base) {
    assert.equal(rgba,item.base.rgba)
    assert.equal(w,item.base.w)
  }
  return {args:[data,w,h],rgba}
}

function validate(boxes) {
  assert(Array.isArray(boxes))
  for (const b of boxes) {
    for (const k of ['x','y','w','h','score']) assert(Number.isFinite(b[k]),k)
    assert(b.w>0 && b.h>0)
    assert.equal(b.label,'person')
  }
}

async function start() {
  const engines = {}, errors = []
  async function close() { await Promise.all(Object.values(engines).map(r => r.close())) }
  try {
    engines.previous = await require('../refine/parallel.cjs').createParallel()
    engines.expanded = await require('./expand.cjs').createExpanded()
    if (live) engines.v262 = require('../../photo-pool.cjs').createPool(weights, {
      threads:8,onError:e => errors.push(e.message)
    })
  } catch (e) { await close(); throw e }
  async function run(item, input, sequence) {
    const outputs = {}, ns = {}
    for (const k of sequence) {
      const start = process.hrtime.bigint()
      const boxes = await engines[k].run(...input.args)
      ns[k] = Number(process.hrtime.bigint()-start)
      assert.deepEqual(errors,[])
      assert.equal(hash(input.args[0]),input.rgba,'Input array changed')
      validate(boxes)
      if (!fresh && k==='previous') assert.deepEqual(boxes,item.prior,'Prior model changed: '+item.id)
      if (spot && k==='v262') assert.deepEqual(boxes,item.base.boxes,'Pool changed: '+item.id)
      const stats = k==='v262' ? {} : engines[k].lastStats
      assert(stats && typeof stats==='object' && !Array.isArray(stats))
      for (const value of Object.values(stats)) assert(Number.isFinite(value))
      outputs[k] = structuredClone({id:item.id, boxes, stats, ns:ns[k]})
    }
    return {outputs,ns}
  }
  return {run,close}
}

function resume() {
  const file = path.join(bench,stage+'.jsonl')
  const rows = []
  let checkpoint = digest(cfg)
  function accept(rec) {
    const h = digest([checkpoint,rec.row])
    assert.equal(rec.sha256,h,'Changed inputs or checkpoint chain')
    checkpoint = h
    rows.push(rec.row)
  }
  if (fs.existsSync(file)) {
    const bytes = read(file), size = bytes.lastIndexOf(10)+1
    if (size < bytes.length) fs.truncateSync(file,size)
    for (const line of bytes.subarray(0,size).toString().split('\n').filter(Boolean))
      accept(JSON.parse(line))
  }
  function append(row) {
    const rec = {row,sha256:digest([checkpoint,row])}
    fs.appendFileSync(file,JSON.stringify(rec)+'\n',{flush:true})
    accept(rec)
  }
  return {rows,append,get checkpoint(){return checkpoint}}
}

function summary(rows) {
  const n = rows.length
  function stats(name) {
    const ns = rows.map(row => row.ns[name]).sort((a,b) => a-b)
    const totalMs = ns.reduce((s,x) => s+x,0)/1e6
    return {totalMs,meanMs:totalMs/n,medianMs:(ns[(n-1)>>1]+ns[n>>1])/2e6,
      p95Ms:ns[Math.ceil(n*.95)-1]/1e6}
  }
  const [v262,previous,expanded] = runners.map(stats)
  return {images:n,v262SeparatePass:!live,v262,previous,expanded,
    previousVsV262:v262.totalMs/previous.totalMs,expandedVsV262:v262.totalMs/expanded.totalMs,
    expandedVsPrevious:previous.totalMs/expanded.totalMs,
    fasterThanV262:rows.filter(r => r.ns.expanded<r.ns.v262).length,
    fasterThanPrevious:rows.filter(r => r.ns.expanded<r.ns.previous).length}
}

function verifyRecord(item,row,base,archive,supplement) {
  assert.equal(row.rgba,base.rgba)
  assert.equal(base.id,item.id)
  assert.equal(base.jpeg,item.jpeg)
  assert.equal(base.h,item.height)
  validate(base.boxes)
  for (const m of runners) assert(Number.isSafeInteger(row.ns[m]) && row.ns[m]>0)
  if (fresh) {
    assert.equal(base.w,item.width)
    assert.equal(base.ns,row.ns.v262)
    assert.equal(sha(fileFor('base',item.key)),row.prediction.v262)
  }
  if (archive) assert.equal(archive[row.i],row.ns.v262)
  if (spot) assert.deepEqual(row.prediction,supplement[row.i].prediction)
  for (const m of models) {
    const file = fileFor(m,item.key)
    assert.equal(sha(file),row.prediction[m],file)
    const result = load(file)
    assert.equal(result.id,item.id)
    validate(result.boxes)
    if (!spot) assert.equal(result.ns,row.ns[m])
    if (m==='previous' && !fresh) assert.deepEqual(result.boxes,item.prior)
  }
}

async function measure(items,archive) {
  cfg.affinity = read('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
  assert.equal(cfg.affinity,'0-7')
  cfg.previous = manifest(path.resolve(__dirname,'../refine'),'parallel.sha256',[
    'parallel.cjs','shards','delta.json','local.json','calibration.json','verify-boxes',
    '../pipe.cjs','../../release/tiny-vision-5k-v26.2.js','../../release/vision-5k-v26.bin'])
  cfg.candidate = manifest(__dirname,'frozen.sha256',['expand.cjs'])
  let supplement
  if (spot) {
    const file = path.join(bench,'fixed.json'), fixedReport = load(file)
    cfg.fixedReport = sha(file)
    const {settings,rows,checkpoint} = fixedReport
    assert.equal(settings.stage,'fixed')
    for (const k of ['script','candidate','previous','fixedBase','fixedPrevious'])
      assert.deepEqual(settings[k],cfg[k])
    assert.equal(rows.length,500)
    assert.equal(checkpoint,rows.reduce((h,r) => digest([h,r]),digest(settings)))
    supplement = rows.slice(0,50)
  }
  for (const m of fresh ? ['base',...models] : models)
    fs.mkdirSync(path.join(dir,m),{recursive:true})
  fs.mkdirSync(bench,{recursive:true})
  const log = resume()
  const begin = log.rows.length
  assert(begin<=items.length)
  const baselines = []
  let engine
  try {
    for (const [i,item] of items.entries()) {
      const {id,key,split,group,jpeg} = item
      const fields = {i,id,split,group,jpeg,order:order(i)}
      let row = log.rows[i]
      if (row) {
        for (const k in fields) assert.deepEqual(row[k],fields[k])
      } else {
        const input = await decode(item)
        const warmup = !engine
        let warm
        if (warmup) {
          engine = await start()
          warm = await engine.run(item,input,fields.order)
        }
        const {outputs,ns} = await engine.run(item,input,fields.order)
        if (warmup) for (const k of fields.order)
          assert.deepEqual(outputs[k].boxes,warm.outputs[k].boxes,k+' warmup mismatch')
        if (!live) ns.v262 = archive[i]
        const prediction = {}
        if (fresh) {
          const baseFile = fileFor('base',key)
          save(baseFile,{id,w:input.args[1],h:input.args[2],jpeg,rgba:input.rgba,
            ns:ns.v262,boxes:outputs.v262.boxes})
          prediction.v262 = sha(baseFile)
        }
        for (const k of models) {
          const file = fileFor(k,key)
          if (spot) {
            assert.equal(supplement[i].id,id)
            assert.equal(supplement[i].rgba,input.rgba)
            assert.deepEqual(outputs[k].boxes,load(file).boxes,k+' spot mismatch')
          } else save(file,outputs[k])
          prediction[k] = sha(file)
        }
        row = {...fields,rgba:input.rgba,warmup,ns,prediction}
      }
      const base = fresh ? load(fileFor('base',key)) : item.base
      verifyRecord(item,row,base,archive,supplement)
      baselines.push(canonical(base))
      if (i>=begin) {
        log.append(row)
        if (i===begin || (i+1)%10===0 || i+1===items.length)
          console.error(stage,i+1,'of',items.length,'RSS MiB',Math.round(process.memoryUsage.rss()/2**20))
        if (i+1-begin>=cfg.batch && i+1<items.length) {
          process.exitCode = 75
          return
        }
      }
    }
  } finally { await engine?.close() }
  const results = {[stage]:summary(log.rows)}
  if (fresh) for (const g of ['people','background'])
    results[g] = summary(log.rows.filter(r => r.group===g))
  save(path.join(bench,stage+'.json'),{settings:cfg,checkpoint:log.checkpoint,
    baseline:digest(baselines),rows:log.rows,results})
  console.error(JSON.stringify(results))
}

async function main() {
  sharp.cache(false)
  sharp.concurrency(1)
  const items = cohort()
  const archive = live ? null : archivedTimes(items)
  if (mode==='verify') {
    for (const item of items) await decode(item)
    console.log(stage,items.length,'decoded frames verified without inference')
    return
  }
  await measure(items,archive)
}
main().catch(e => { console.error(e); process.exitCode = 1 })
