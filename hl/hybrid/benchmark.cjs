// See benchmark.sh. All public timings cover decoded RGBA -> detections.
// The first two cohorts have archived v26.2 pool timings on the same RGBA.
// The final cohort runs both detectors live, alternating their order.
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const {createHash} = require('node:crypto')
const sharp = require('sharp')
const Model = require('../../release/tiny-vision-5k-v26.2.js')
const {createPool} = require('../../photo-pool.cjs')

const [fixed, fresh4, fresh5, out, stage, mode] = process.argv.slice(2)
assert(['fixed','fresh','unseen'].includes(stage))
assert(!mode || mode === 'verify')
const live = stage === 'unseen'
const dir = path.join(out, stage)
const bench = path.join(out, 'bench')
const checkpoints = path.join(bench, stage)
const imageDir = stage === 'fixed' ? fixed : path.join(live ? fresh5 : fresh4, 'data')
const read = fs.readFileSync
const load = file => JSON.parse(read(file))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const sha = file => hash(read(file))
const digest = obj => hash(JSON.stringify(obj))
const referenceHash = {
  fixed:'1b94b6af5a439596e867fcf39e0687ee7eaf3fe0092939095453f6f06c226e9d',
  fresh:'dc750cdc0f257fa98cb4c445f3e97e1176b56c9508969a58bc78540755c1c794'
}
// Canonical hashes omit elapsed times and retain the original outputs.
const baselineHash = {
  fixed:'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac',
  fresh:'9fe1db1ec8a621d566bb7052aecb458828d6a5276f05a1e7655e54e8529479bf',
  unseen:'4e562e0d12ec28d3548a4d73e7ae96d30908ccefe061648abf84f088b5fa8621'
}
const ref = load('results/coco26.2.json').settings
const weights = read('release/vision-5k-v26.bin')
const cfg = {
  stage, node:process.version, sharp:sharp.versions.sharp, platform:process.platform,
  arch:process.arch, cpu:os.cpus()[0].model.trim(), repeats:1, workers:8,
  batch:live ? 25 : 50, warmup:'first frame once per active detector in each process',
  v262Timing:live ? 'live, alternating with hybrid' : 'separate, archived worker-pool measurement',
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
  const extra = stage !== 'fixed'
  const source = extra ? live ? fresh5 : fresh4 : 'corpus'
  const file = extra ? path.join(source,'labels.json') : 'results/pose11-boxes.json'
  const labels = load(file)
  cfg.labels[stage] = sha(file)
  const rows = []
  for (const split of extra ? ['fresh'] : ['val8','check8']) {
    const group = extra ? labels : labels[split]
    const manifest = path.join(source, split + '.csv')
    const csv = read(manifest).toString().trim().split(/\r?\n/).slice(1)
    cfg.manifests[split] = sha(manifest)
    assert.equal(csv.length, group.length)
    group.forEach(({id, width, height}, i) => {
      const [imageId, jpeg] = csv[i].split(',')
      assert.equal(Number(imageId), id)
      const key = String(id).padStart(12, '0')
      const jpg = path.join(imageDir, key + '.jpg')
      const base = load(path.join(dir, 'base', key + '.json'))
      assert.equal(base.id, id)
      assert.equal(base.jpeg, jpeg, key)
      assert.equal(base.h, height)
      if (width !== undefined) assert.equal(base.w, width)
      assert.equal(sha(jpg), jpeg, key)
      rows.push({id, key, split, jpg, base})
    })
  }
  assert.equal(rows.length, {fixed:500, fresh:200, unseen:115}[stage])
  assert.equal(new Set(rows.map(r => r.id)).size, rows.length)
  cfg.baseline = digest(rows.map(({base:b}) => [b.id,b.jpeg,b.rgba,b.w,b.h,b.boxes]))
  if (baselineHash[stage]) assert.equal(cfg.baseline, baselineHash[stage])
  return rows
}

function loadArchive(items) {
  const file = 'hl/large/results/' + stage + '.json'
  cfg.reference = sha(file)
  assert.equal(cfg.reference, referenceHash[stage])
  const {settings, rows, checkpoint} = load(file)
  assert.equal(settings.stage, stage)
  assert.equal(settings.labels, cfg.labels[stage])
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

function summary(rows) {
  const n = rows.length
  function stats(name) {
    const ns = rows.map(row => row.ns[name]).sort((a,b) => a-b)
    const totalMs = ns.reduce((s,x) => s+x, 0)/1e6
    return {totalMs, meanMs:totalMs/n, medianMs:(ns[(n-1)>>1]+ns[n>>1])/2e6,
      p95Ms:ns[Math.ceil(n*.95)-1]/1e6}
  }
  const v262 = stats('v262'), hybrid = stats('hybrid')
  return {images:n, v262SeparatePass:!live, v262, hybrid, speedup:v262.totalMs/hybrid.totalMs,
    fasterPhotos:rows.filter(r => r.ns.hybrid < r.ns.v262).length}
}

async function main() {
  sharp.cache(false)
  sharp.concurrency(1)
  const items = cohort()
  const archive = live ? null : loadArchive(items)
  if (mode === 'verify') {
    for (const item of items) await decode(item)
    console.log(stage, items.length, 'baseline frames verified', cfg.baseline)
    return
  }
  await measure(items, archive)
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
  const {createHybrid} = require('./hybrid.cjs')
  const candidate = await createHybrid()
  let pool
  const errors = []
  if (live) {
    const model = new Model(weights)
    assert(model.kernels)
    pool = createPool(weights, {threads:8, model, onError:e => errors.push(e.message)})
  }
  async function run(args, item, order) {
    const {base, id} = item
    let output
    const ns = {}
    for (const key of order) {
      const runner = key === 'hybrid' ? candidate : pool
      const t = process.hrtime.bigint()
      const boxes = await runner.run(...args)
      ns[key] = Number(process.hrtime.bigint() - t)
      assert.deepEqual(errors, [])
      assert.equal(hash(args[0]), base.rgba, 'Input array changed')
      if (key === 'v262') {
        assert.deepEqual(boxes, base.boxes, 'Pool disagrees with baseline on ' + id)
      } else {
        // Detach the object from any scratch arrays reused by the detector.
        output = structuredClone({id, boxes, stats:candidate.lastStats, ns:ns.hybrid})
        validate(output, id)
      }
    }
    return {output, ns}
  }
  async function close() {
    try { await candidate.close() }
    finally { await pool?.close() }
  }
  return {run, close}
}

async function measure(items, archive) {
  cfg.affinity = read('/proc/self/status').toString().match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
  assert.equal(cfg.affinity, '0-7')
  cfg.candidate = {}
  for (const file of ['hybrid.cjs','propose','rank.json','../pipe.cjs'])
    cfg.candidate[file] = sha(path.join(__dirname, file))
  const predictions = path.join(dir, 'hybrid')
  fs.mkdirSync(predictions, {recursive:true})
  fs.mkdirSync(checkpoints, {recursive:true})
  const stamp = path.join(checkpoints, 'settings.json')
  if (fs.existsSync(stamp)) assert.deepEqual(load(stamp), cfg, 'Measurement inputs changed')
  else save(stamp, cfg)
  let previous = digest(cfg), engine, measured = 0, gap = false
  const rows = []
  try {
    for (const [i,item] of items.entries()) {
      const {id, base, key, split} = item
      const file = path.join(predictions, key + '.json')
      const done = path.join(checkpoints, key + '.json')
      const order = !live ? ['hybrid'] : i%2 ? ['hybrid','v262'] : ['v262','hybrid']
      const fields = {i, id, split, order, rgba:base.rgba, jpeg:base.jpeg}
      const cached = fs.existsSync(done)
      let rec
      if (cached) {
        assert(!gap, 'Gap in checkpoint chain')
        rec = load(done)
        for (const k in fields) assert.deepEqual(rec.row[k], fields[k])
        assert.equal(sha(file), rec.row.prediction, file)
        const output = load(file)
        validate(output, id)
        assert.equal(output.ns, rec.row.ns.hybrid)
      } else {
        gap = true
        const args = await decode(item)
        const warmup = !engine
        let warm
        if (warmup) {
          engine = await start()
          warm = await engine.run(args, item, order)
        }
        const {output, ns} = await engine.run(args, item, order)
        if (warmup) assert.deepEqual(output.boxes, warm.output.boxes, 'Hybrid warmup mismatch')
        if (archive) ns.v262 = archive[i]
        save(file, output)
        const row = {...fields, warmup, ns, prediction:sha(file)}
        rec = {row, sha256:digest([previous,row])}
        measured++
      }
      assert.equal(rec.sha256, digest([previous, rec.row]))
      if (archive) assert.equal(rec.row.ns.v262, archive[i])
      for (const k of ['v262','hybrid']) assert(Number.isSafeInteger(rec.row.ns[k]) && rec.row.ns[k] > 0)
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
  const results = {[stage]:summary(rows)}
  save(path.join(bench, stage + '.json'), {settings:cfg, checkpoint:previous, rows, results})
  console.error(JSON.stringify(results))
}

main().catch(e => { console.error(e); process.exitCode = 1 })
