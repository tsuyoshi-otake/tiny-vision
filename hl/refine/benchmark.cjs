// See benchmark.sh. Fixed pairs local vs refined, with the v26.2 production
// timings from the previous study. Fresh and spot run all three detectors.
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const {createHash} = require('node:crypto')
const sharp = require('sharp')
const Model = require('../../release/tiny-vision-5k-v26.2.js')
const {createPool} = require('../../photo-pool.cjs')

const [fixed, fresh6, out, stage, mode] = process.argv.slice(2)
assert(['fixed','fresh','spot'].includes(stage))
assert(!mode || mode === 'verify')
const live = stage !== 'fixed', fresh = stage === 'fresh', spot = stage === 'spot'
const dir = path.join(out, fresh ? 'fresh' : 'fixed')
const bench = path.join(out, 'bench')
const checks = path.join(bench, stage)
const read = fs.readFileSync
const load = file => JSON.parse(read(file))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const sha = file => hash(read(file))
const digest = obj => hash(JSON.stringify(obj))
const models = ['local','refined']
const fixedLocal = '358418d5025b52ee345f7e35827e29355643089dda30b67a78bab7ffc34f77e9'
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
  fs.writeFileSync(tmp, JSON.stringify(value) + '\n')
  fs.renameSync(tmp, file)
}

function cohort() {
  const source = fresh ? fresh6 : 'corpus'
  const imageDir = fresh ? path.join(fresh6,'data') : fixed
  const file = fresh ? path.join(source,'labels.json') : 'results/pose11-boxes.json'
  const labels = load(file)
  const ablations = !fresh && fs.existsSync(path.join(dir, 'ablation'))
  cfg.labels[stage] = sha(file)
  const rows = []
  for (const split of fresh ? ['fresh'] : ['val8','check8']) {
    const group = fresh ? labels : labels[split]
    const manifest = path.join(source, split + '.csv')
    const [header, ...csv] = read(manifest).toString().trim().split(/\r?\n/)
    cfg.manifests[split] = sha(manifest)
    assert.equal(csv.length, group.length)
    if (fresh) assert.equal(header.split(',').at(-1), 'group')
    group.forEach(({id, width, height, gt, ignore}, i) => {
      const fields = csv[i].split(',')
      const [imageId, jpeg] = fields
      const category = fresh ? fields.at(-1) : 'people'
      assert.equal(Number(imageId), id)
      assert.equal(category, fresh && i >= 150 ? 'background' : 'people')
      assert(category === 'people' ? gt.length > 0 : gt.length === 0 && ignore.length === 0)
      const key = String(id).padStart(12, '0')
      const jpg = path.join(imageDir, key + '.jpg')
      const base = load(path.join(dir, 'base', key + '.json'))
      assert.equal(base.id, id)
      assert.equal(base.jpeg, jpeg, key)
      assert.equal(base.h, height)
      if (width !== undefined) assert.equal(base.w, width)
      assert.equal(sha(jpg), jpeg, key)
      const row = {id, key, split, group:category, jpg, base}
      if (ablations) {
        const old = load(path.join(dir, 'ablation', key + '.json'))
        assert.equal(old.id, id)
        assert.equal(old.rgba, base.rgba)
        row.prior = old.local
      }
      rows.push(row)
    })
  }
  assert.equal(rows.length, fresh ? 200 : 500)
  assert.equal(new Set(rows.map(r => r.id)).size, rows.length)
  cfg.baseline = digest(rows.map(({base:b}) => [b.id,b.jpeg,b.rgba,b.w,b.h,b.boxes]))
  if (fresh) {
    assert.equal(cfg.labels[stage], '0fc159bc03d27a8211916f470fb10ab3df305020f556d9180dcb7f091f9e810f')
    assert.equal(cfg.manifests.fresh, '852291b910973359a22203431e7099d6fc88e212efc660b10b551c1a1d10994c')
    assert.equal(cfg.baseline, 'aa65818cf94e0b2d4128aaf9e8cbfabef45efc5b942fd68a23fddbb68bf25af6')
  } else {
    assert.equal(cfg.baseline, 'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac')
    cfg.oldLocal = fixedLocal
    if (ablations) assert.equal(digest(rows.map(r => [r.id,r.base.rgba,r.prior])), fixedLocal)
  }
  return spot ? rows.slice(0,50) : rows
}

function archivedTimes(items) {
  const file = 'hl/large/results/fixed.json'
  cfg.reference = sha(file)
  assert.equal(cfg.reference, '1b94b6af5a439596e867fcf39e0687ee7eaf3fe0092939095453f6f06c226e9d')
  const {settings, rows, checkpoint} = load(file)
  assert.equal(settings.stage, 'fixed')
  assert.equal(settings.labels, cfg.labels.fixed)
  assert.equal(settings.affinity, '0-7')
  for (const k of ['weights','js','pool']) assert.equal(settings[k], cfg[k])
  cfg.referenceSystem = {node:settings.node, sharp:settings.sharp, cpu:settings.cpu}
  const chain = rows.reduce((prev, row) => digest([prev, row]), digest(settings))
  assert.equal(chain, checkpoint)
  assert.equal(rows.length, items.length)
  return rows.map((r,i) => {
    assert.equal(r.i, i)
    assert.equal(r.id, items[i].id)
    assert.equal(r.split, items[i].split)
    assert.equal(r.rgba, items[i].base.rgba)
    assert(Number.isSafeInteger(r.ns.v262) && r.ns.v262 > 0)
    return r.ns.v262
  })
}

async function decode({jpg, base:b}) {
  const {data, info} = await sharp(read(jpg)).toColourspace('srgb').ensureAlpha()
    .raw().toBuffer({resolveWithObject:true})
  assert.equal(info.width, b.w)
  assert.equal(info.height, b.h)
  assert.equal(data.length, b.w*b.h*4)
  assert.equal(hash(data), b.rgba, jpg)
  return [data, b.w, b.h]
}

function order(i) {
  if (!live) return i % 2 ? ['refined','local'] : ['local','refined']
  const runners = ['v262','local','refined']
  const permutations = [[0,1,2],[1,2,0],[2,0,1],[2,1,0],[1,0,2],[0,2,1]]
  return permutations[i%6].map(k => runners[k])
}

function summary(rows) {
  const n = rows.length
  function stats(name) {
    const ns = rows.map(row => row.ns[name]).sort((a,b) => a-b)
    const totalMs = ns.reduce((s,x) => s+x, 0)/1e6
    return {totalMs, meanMs:totalMs/n, medianMs:(ns[(n-1)>>1]+ns[n>>1])/2e6,
      p95Ms:ns[Math.ceil(n*.95)-1]/1e6}
  }
  const v262 = stats('v262'), local = stats('local'), refined = stats('refined')
  return {images:n, v262SeparatePass:!live, v262, local, refined,
    localVsV262:v262.totalMs/local.totalMs, refinedVsV262:v262.totalMs/refined.totalMs,
    refinedVsLocal:local.totalMs/refined.totalMs,
    fasterThanV262:rows.filter(r => r.ns.refined < r.ns.v262).length,
    fasterThanLocal:rows.filter(r => r.ns.refined < r.ns.local).length}
}

function validate(output, id) {
  assert.equal(output.id, id)
  assert(Number.isSafeInteger(output.ns) && output.ns > 0)
  assert(output.stats && typeof output.stats === 'object' && !Array.isArray(output.stats))
  for (const v of Object.values(output.stats)) assert(Number.isFinite(v), 'Invalid lastStats')
  assert(Array.isArray(output.boxes))
  for (const b of output.boxes) {
    for (const k of ['x','y','w','h','score']) assert(Number.isFinite(b[k]), k)
    assert(b.w > 0 && b.h > 0)
    assert.equal(b.label, 'person')
  }
}

async function start() {
  const {createHybrid} = require('../hybrid/hybrid.cjs')
  const {createRefined} = require('./refine.cjs')
  const runners = {local:await createHybrid({mode:'local'}), refined:await createRefined()}
  const errors = []
  if (live) {
    const model = new Model(weights)
    assert(model.kernels)
    runners.v262 = createPool(weights, {threads:8, model, onError:e => errors.push(e.message)})
  }
  async function run(args, item, sequence) {
    const {base,id} = item
    const outputs = {}, ns = {}
    for (const k of sequence) {
      const runner = runners[k]
      const start = process.hrtime.bigint()
      const boxes = await runner.run(...args)
      ns[k] = Number(process.hrtime.bigint() - start)
      assert.deepEqual(errors, [])
      assert.equal(hash(args[0]), base.rgba, 'Input array changed')
      if (k === 'v262') {
        assert.deepEqual(boxes, base.boxes, 'Pool disagrees with baseline on ' + id)
      } else {
        outputs[k] = structuredClone({id, boxes, stats:runner.lastStats, ns:ns[k]})
        validate(outputs[k], id)
        if (k === 'local' && item.prior) assert.deepEqual(boxes, item.prior, 'Local changed on ' + id)
      }
    }
    return {outputs, ns}
  }
  const close = () => Promise.all(Object.values(runners).map(r => r.close()))
  return {run, close}
}

async function measure(items, archive) {
  cfg.affinity = read('/proc/self/status').toString().match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
  assert.equal(cfg.affinity, '0-7')
  cfg.candidate = {}
  for (const file of ['refine.cjs','local.cjs','delta.json','local.json','verify-boxes','calibration.json',
    '../hybrid/hybrid.cjs','../hybrid/propose','../hybrid/rank.json','../pipe.cjs',
    '../../release/tiny-vision-5k-v26.2.js','../../release/vision-5k-v26.bin'])
    cfg.candidate[file] = sha(path.join(__dirname,file))
  for (const line of read('hl/hybrid/results/frozen.sha256').toString().trim().split('\n')) {
    const [expected,file] = line.split(/\s+/)
    assert.equal(sha(path.resolve('hl/hybrid',file)), expected, file)
  }
  let supplement
  if (spot) {
    const source = path.join(bench,'fixed.json')
    const saved = load(source)
    assert.deepEqual(saved.settings.candidate, cfg.candidate)
    assert.equal(saved.rows.length,500)
    assert.equal(saved.checkpoint, saved.rows.reduce((prev,r) => digest([prev,r]), digest(saved.settings)))
    cfg.fixedReport = sha(source)
    supplement = saved.rows.slice(0,50)
  }
  for (const m of models) fs.mkdirSync(path.join(dir,m), {recursive:true})
  fs.mkdirSync(checks, {recursive:true})
  const stamp = path.join(checks,'settings.json')
  if (fs.existsSync(stamp)) assert.deepEqual(load(stamp), cfg, 'Measurement inputs changed')
  else save(stamp, cfg)
  let previous = digest(cfg), engine, measured = 0, gap = false
  const rows = [], localArchive = []
  try {
    for (const [i,item] of items.entries()) {
      const {id, base, key, split, group} = item
      const done = path.join(checks, key + '.json')
      const files = Object.fromEntries(models.map(k => [k,path.join(dir,k,key+'.json')]))
      const fields = {i, id, split, group, order:order(i), rgba:base.rgba, jpeg:base.jpeg}
      const cached = fs.existsSync(done)
      let rec
      if (cached) {
        assert(!gap, 'Gap in checkpoint chain')
        rec = load(done)
        for (const k in fields) assert.deepEqual(rec.row[k], fields[k])
      } else {
        gap = true
        const args = await decode(item)
        const warmup = !engine
        let warm
        if (warmup) {
          engine = await start()
          warm = await engine.run(args,item,fields.order)
        }
        const {outputs, ns} = await engine.run(args,item,fields.order)
        if (archive) ns.v262 = archive[i]
        const prediction = {}
        for (const k of models) {
          const file = files[k]
          if (warmup) assert.deepEqual(outputs[k].boxes, warm.outputs[k].boxes, k+' warmup mismatch')
          if (spot) {
            assert.equal(supplement[i].id, id)
            assert.equal(supplement[i].rgba, base.rgba)
            assert.deepEqual(outputs[k].boxes, load(file).boxes, k+' changed in spot replay')
          } else save(file, outputs[k])
          prediction[k] = sha(file)
        }
        const row = {...fields, warmup, ns, prediction}
        rec = {row, sha256:digest([previous,row])}
        measured++
      }
      assert.equal(rec.sha256, digest([previous, rec.row]))
      if (archive) assert.equal(rec.row.ns.v262, archive[i])
      if (spot) assert.deepEqual(rec.row.prediction, supplement[i].prediction)
      for (const m of ['v262', ...models]) assert(Number.isSafeInteger(rec.row.ns[m]) && rec.row.ns[m] > 0)
      for (const m of models) {
        const file = files[m]
        assert.equal(sha(file), rec.row.prediction[m], file)
        const output = load(file)
        validate(output, id)
        if (!spot) assert.equal(output.ns, rec.row.ns[m])
        if (m === 'local' && !fresh) {
          if (item.prior) assert.deepEqual(output.boxes, item.prior)
          localArchive.push([id,base.rgba,output.boxes])
        }
      }
      if (!cached) {
        save(done, rec)
        console.log(JSON.stringify(rec))
      }
      rows.push(rec.row)
      previous = rec.sha256
      if (!cached && (measured === 1 || measured % 10 === 0))
        console.error(stage, i+1, 'of', items.length, 'RSS MiB', Math.round(process.memoryUsage.rss()/2**20))
      if (measured >= cfg.batch && rows.length < items.length) {
        process.exitCode = 75
        return
      }
    }
  } finally {
    if (engine) await engine.close()
  }
  if (stage === 'fixed') assert.equal(digest(localArchive), fixedLocal)
  const results = {[stage]:summary(rows)}
  if (fresh) for (const g of ['people','background']) results[g] = summary(rows.filter(r => r.group === g))
  save(path.join(bench, stage + '.json'), {settings:cfg, checkpoint:previous, rows, results})
  console.error(JSON.stringify(results))
}

async function main() {
  sharp.cache(false)
  sharp.concurrency(1)
  const items = cohort()
  const archive = live ? null : archivedTimes(items)
  if (mode === 'verify') {
    for (const item of items) await decode(item)
    console.log(stage, items.length, 'baseline frames verified', cfg.baseline)
    return
  }
  await measure(items,archive)
}
main().catch(e => { console.error(e); process.exitCode = 1 })
