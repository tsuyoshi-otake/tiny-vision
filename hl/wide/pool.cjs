// See benchmark.sh for inputs and restart instructions. Timing boundaries
// match hl/parallel.cjs and hl/pipe.cjs. No image decode or hashing is timed.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const assert = require('node:assert/strict')
const {createHash} = require('node:crypto')
const sharp = require('sharp')
const Model = require('../../release/tiny-vision-5k-v26.2.js')
const {createPool} = require('../../photo-pool.cjs')
const {detector} = require('../pipe.cjs')
const [fixed, fresh, exp2, exp3, stage, log] = process.argv.slice(2)
const reference = stage === 'reference'
const third = stage === 'third'
assert(reference || ((stage === 'native' || third) && !log))
const dir = path.join(exp3, 'bench')
const dest = path.join(dir, stage)
const read = fs.readFileSync
const load = file => JSON.parse(read(file))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const sha = file => hash(read(file))
const digest = obj => hash(JSON.stringify(obj))
const tiny = 'hl/round2/person', wide = 'hl/wide/person'
const files = {fixed:'results/pose11-boxes.json', fresh:path.join(fresh, 'labels.json')}
const {val8, check8} = load(files.fixed)
const heldOut = load(files.fresh)
assert.deepEqual([val8.length, check8.length, heldOut.length], [200, 300, 200])
const weights = read('release/vision-5k-v26.bin')
const ref = load('results/coco26.2.json').settings
const js = sha('release/tiny-vision-5k-v26.2.js')
assert.equal(hash(weights), ref.weights)
assert.equal(js, ref.js[1])
const affinity = read('/proc/self/status').toString().match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
assert.equal(affinity, '0-7')
const names = third ? ['v262', 'tiny', 'wide'] : reference ? ['v262', 'tiny'] : ['tiny', 'wide']
// Rotate all six orderings on the additional 200 images. Each model runs
// once per photo. The same schedule continues over process boundaries.
function runOrder(index) {
  if (!third) return index % 2 ? [...names].reverse() : names
  const rotations = [[0,1,2], [1,2,0], [2,0,1], [2,1,0], [1,0,2], [0,2,1]]
  return rotations[index % 6].map(i => names[i])
}
const cfg = {stage, names, node:process.version, sharp:sharp.versions.sharp,
  platform:process.platform, arch:process.arch, cpu:os.cpus()[0].model.trim(), affinity,
  threads:reference || third ? 8 : 1, repeats:1, warmup:'once per detector at process start',
  script:sha(__filename), pipe:sha('hl/pipe.cjs'), pool:sha('photo-pool.cjs'),
  js, weights:ref.weights, tiny:sha(tiny), tinyBytes:read(tiny).length,
  ...(reference ? {} : {wide:sha(wide), wideBytes:read(wide).length}),
  labels:third ? {fresh:sha(files.fresh)} : {fixed:sha(files.fixed), fresh:sha(files.fresh)}, inputs:{}}
assert.equal(cfg.tiny, read('hl/round2/results/frozen.sha256').toString().split(/\s+/)[0])

function save(file, value) {
  const tmp = file + '.tmp'
  fs.writeFileSync(tmp, JSON.stringify(value) + '\n')
  fs.renameSync(tmp, file)
}

// The old runner printed the (index, split, id, ordered timing map) only
// after comparing both complete box lists and rechecking both RGBA hashes.
// Preserve the original prefix exactly. Never select rows by measured speed.
function prefix() {
  if (!log) return []
  assert.equal(sha(log), 'a16b6bcf97ed49d2e5e8cde163e42f9b7223107b7872563867b5b2cfbba9cda5')
  assert.equal(sha('hl/parallel.cjs'), '176ddf04e768e22ab6ad31e6f6800d5d0838d0a0fdf73c9f8ea06eae4225a9ee')
  assert.equal(sha('hl/round2/bench.sh'), 'f5e6d255f8cce3d81450e281cfec830f12d0f0ce2b7c9f9f350856b5febb9718')
  assert.equal(cfg.tiny, '4f28d947187eff842bcd2e21c43e41014d915ad242fdf094e4535d3892c81cd1')
  assert.equal(cfg.labels.fresh, '5926027de92029c8d40f75c02a3359fd1c5b3b1859432d8538892b6802a830d8')
  const lines = read(log).toString().trim().split('\n')
  assert.match(lines.pop(), /Killed .*STRIDE=1 taskset .*hl\/parallel.cjs hl\/round2\/person/)
  assert.equal(lines.length, 631)
  cfg.prefix = {count:lines.length, log:sha(log), runner:sha('hl/parallel.cjs'),
    launcher:sha('hl/round2/bench.sh')}
  return lines.map((line, index) => {
    const [n, split, id, json] = line.split(' ')
    const ns = JSON.parse(json)
    assert.equal(+n, index + 1)
    assert.deepEqual(Object.keys(ns), index % 2 ? ['hl', 'v262'] : ['v262', 'hl'])
    return {id:+id, split, ns:{v262:ns.v262, tiny:ns.hl}}
  })
}

// Check the saved results against compare.cjs lane manifests and each tuple's
// SHA-256. Baseline records are independently joined by image ID and source.
function ledger(root, cohort, key, count) {
  const folder = third ? root : path.join(root, cohort)
  const {settings:s} = load(path.join(folder, 'totals.json'))
  assert.equal(s.executable, cfg[key])
  assert.equal(s.labels, cfg.labels[cohort])
  assert.equal(s.weights, cfg.weights)
  assert.equal(s.js, js)
  assert.equal(s.node, cfg.node)
  assert.equal(s.sharp, cfg.sharp)
  assert.equal(s.pipe, cfg.pipe)
  const entries = []
  for (let i = 0; i < s.lanes; i++) {
    const part = load(path.join(folder, 'part-' + i + '.json'))
    assert.equal(part.signature, digest(s))
    assert.equal(part.part, i)
    part.rows.forEach(({i:j, sha}, k) => {
      assert.equal(j, i + k*s.lanes)
      entries[j] = sha
    })
  }
  assert.equal(entries.length, count)
  cfg.inputs[key + '_' + cohort] = digest(entries)
  return (file, index) => {
    const b = read(path.join(folder, file))
    assert.equal(hash(b), entries[index], file)
    return JSON.parse(b)
  }
}

function photos(cohort, labels) {
  const extra = cohort === 'fresh'
  const data = extra ? path.join(fresh, 'data') : fixed
  const base = third ? path.join(exp3, 'third/base') : path.join(exp2, extra ? 'new' : 'base')
  const prior = third ? path.join(exp3, 'third/small') : path.join(exp2, 'newhl')
  const saved = {tiny:ledger(prior, cohort, 'tiny', labels.length)}
  if (!reference) saved.wide = ledger(third ? path.join(exp3, 'third/wide') : exp3,
                                     cohort, 'wide', labels.length)
  return labels.map(({id, height}, i) => {
    const split = extra ? 'fresh' : i < val8.length ? 'val8' : 'check8'
    const key = String(id).padStart(12, '0')
    return {id, height, split, i, file:key + '.json', base:path.join(base, key + '.json'),
      jpg:path.join(data, key + '.jpg'), saved}
  })
}

async function image(p, decode) {
  const source = read(p.base)
  const b = JSON.parse(source)
  assert.equal(b.id, p.id)
  assert.equal(b.h, p.height)
  const jpeg = read(p.jpg)
  assert.equal(hash(jpeg), b.jpeg)
  const boxes = {v262:b.boxes}
  for (const [name, lookup] of Object.entries(p.saved)) {
    const r = lookup(p.file, p.i)
    assert.equal(r.id, p.id)
    assert.equal(r.split, p.split)
    assert.equal(r.i, p.i)
    assert.equal(r.source, hash(source))
    for (const k of ['jpeg','rgba','w','h']) assert.equal(r[k], b[k])
    assert.deepEqual(r.v262.boxes, b.boxes)
    boxes[name] = r.hl.boxes
  }
  if (!decode) return {rgba:b.rgba}
  const {data, info} = await sharp(jpeg).toColourspace('srgb').ensureAlpha().raw()
    .toBuffer({resolveWithObject:true})
  assert.equal(info.width, b.w)
  assert.equal(info.height, b.h)
  assert.equal(data.length, b.w*b.h*4)
  assert.equal(hash(data), b.rgba)
  return {args:[data, b.w, b.h], boxes, rgba:b.rgba}
}

function start() {
  const errors = []
  let pool
  if (reference || third) {
    const model = new Model(weights)
    assert(model.kernels)
    pool = createPool(weights, {threads:8, model, onError:e => errors.push(e.message)})
  }
  const native = {tiny:detector(tiny)}
  if (!reference) native.wide = detector(wide)
  const kill = () => Object.values(native).forEach(proc => proc.kill())
  const watchdog = setTimeout(kill, 120000)
  async function measure(frame, order) {
    const ns = {}
    for (const name of order) {
      watchdog.refresh()
      let boxes
      if (name === 'v262') {
        const t = process.hrtime.bigint()
        boxes = await pool.run(...frame.args)
        ns[name] = Number(process.hrtime.bigint() - t)
      } else {
        const result = await native[name].run(...frame.args)
        ns[name] = result.ns
        boxes = result.boxes
      }
      assert.deepEqual(errors, [])
      assert.deepEqual(boxes, frame.boxes[name], name + ' output mismatch')
      assert.equal(hash(frame.args[0]), frame.rgba)
    }
    return ns
  }
  async function close() {
    try {
      for (const proc of Object.values(native)) await proc.finish()
    } finally {
      clearTimeout(watchdog)
      kill()
      await pool?.close()
    }
  }
  return {measure, close}
}

function stats(rows, name) {
  const times = rows.map(r => r.ns[name]).sort((a,b) => a-b)
  const totalMs = times.reduce((a,b) => a+b, 0)/1e6, n = times.length
  return {totalMs, meanMs:totalMs/n, medianMs:(times[(n-1)>>1]+times[n>>1])/2e6,
    p95Ms:times[Math.ceil(n*.95)-1]/1e6}
}

function report(rows, keys = names) {
  if (third) {
    const [v262, tiny, wide] = names.map(name => stats(rows, name))
    return {fresh3:{images:rows.length, v262, tiny, wide,
      tinyVsV262:v262.totalMs/tiny.totalMs, wideVsTiny:tiny.totalMs/wide.totalMs,
      wideVsV262:v262.totalMs/wide.totalMs}}
  }
  const result = {}
  for (const [key, batch] of Object.entries({fixed:rows.slice(0,500), fresh:rows.slice(500), combined:rows})) {
    const [a,b] = keys
    const first = stats(batch, a), second = stats(batch, b)
    result[key] = {images:batch.length, [a]:first, [b]:second, speedup:first.totalMs/second.totalMs}
  }
  return result
}

function merge(a, b) {
  assert.equal(a.settings.stage, 'reference')
  assert.deepEqual(a.settings.names, ['v262', 'tiny'])
  for (const key of ['tiny_fixed','tiny_fresh'])
    assert.equal(a.settings.inputs[key], b.settings.inputs[key])
  const chain = a.rows.reduce((prev, row) => digest([prev, row]), digest(a.settings))
  assert.equal(chain, a.checkpoint, 'Reference checkpoint mismatch')
  assert.deepEqual(a.results, report(a.rows, a.settings.names))
  for (const k of ['js','weights','tiny','affinity','pipe','node','sharp','labels','cpu'])
    assert.deepEqual(a.settings[k], b.settings[k])
  assert.equal(a.rows.length, b.rows.length)
  a.rows.forEach((r,i) => {
    for (const k of ['id','split','i','rgba']) assert.equal(r[k], b.rows[i][k])
  })
  const results = {}
  for (const key of ['fixed','fresh','combined']) {
    const x = a.results[key], y = b.results[key]
    results[key] = {images:x.images, v262:x.v262, tinyReference:x.tiny, tinyNative:y.tiny, wide:y.wide,
      tinyVsV262:x.speedup, wideVsTiny:y.speedup, wideVsV262SeparatePass:x.v262.totalMs/y.wide.totalMs}
  }
  save(path.join(dir, 'summary.json'), {method:'v26.2 vs tiny; tiny vs wide. v26.2 vs wide uses separate passes.',
    reference:digest(a), native:digest(b), results})
}

async function main() {
  sharp.cache(false)
  sharp.concurrency(1)
  fs.mkdirSync(dest, {recursive:true})
  const imported = prefix()
  if (stage === 'native') assert(fs.existsSync(path.join(dir,'reference.json')),
    'Complete reference measurements before native measurements')
  const items = third ? photos('fresh', heldOut) :
    photos('fixed', val8.concat(check8)).concat(photos('fresh', heldOut))
  assert.equal(new Set(items.map(p => p.id)).size, third ? 200 : 700)
  const settings = path.join(dest, 'settings.json')
  if (fs.existsSync(settings)) {
    const prior = load(settings)
    // The historical 700-frame reference completed before adding third mode.
    // Allow reading that finished chain. Never mix versions during measurement.
    if (reference && log && fs.existsSync(path.join(dest, '699.json')) &&
        prior.script === 'a8f9f801497eaa2a039d50cf65de8d867e9009552db1ffa92de8f1dd93526b97') {
      cfg.script = prior.script
    }
    assert.deepEqual(prior, cfg, 'Changed measurement inputs')
  } else save(settings, cfg)
  let previous = digest(cfg), engine, measured = 0, gap = false
  const rows = []
  const batch = Number(process.env.BATCH || (third ? 25 : reference ? 80 : 700))
  assert(Number.isInteger(batch) && batch > 0)
  try {
    for (const [index, p] of items.entries()) {
      const file = path.join(dest, String(index).padStart(3, '0') + '.json')
      const cached = fs.existsSync(file)
      const prior = imported[index]
      const frame = await image(p, !cached)
      const order = runOrder(index)
      const fields = {id:p.id, split:p.split, i:p.i, rgba:frame.rgba, first:order[0]}
      if (third) fields.order = order.join(',')
      let rec
      if (cached) {
        assert(!gap, 'Gap in checkpoint chain')
        rec = load(file)
        for (const k in fields) assert.equal(rec.row[k], fields[k])
      } else {
        gap = true
        let ns, warmup = false
        if (prior) {
          assert.equal(prior.id, p.id)
          assert.equal(prior.split, p.split)
          warmup = index === 0
          ns = prior.ns
        } else {
          if (!engine) {
            engine = start()
            warmup = true
            await engine.measure(frame, order)
          }
          ns = await engine.measure(frame, order)
          measured++
        }
        const row = {...fields, source:prior ? 'round2-log' : 'timed', warmup, ns}
        rec = {row, sha256:digest([previous, row])}
      }
      assert.equal(rec.sha256, digest([previous, rec.row]))
      assert.equal(rec.row.source, prior ? 'round2-log' : 'timed')
      if (prior) assert.deepEqual(rec.row.ns, prior.ns)
      for (const key of names) assert(Number.isSafeInteger(rec.row.ns[key]) && rec.row.ns[key] > 0)
      if (!cached) {
        save(file, rec)
        console.log(JSON.stringify({index, ...rec}))
      }
      previous = rec.sha256
      rows.push(rec.row)
      if (!cached && measured && (measured % 10 === 0 || measured === 1))
        console.error(stage, index + 1, 'of', items.length, 'RSS MiB', Math.round(process.memoryUsage.rss()/2**20))
      if (measured >= batch && rows.length < items.length) {
        process.exitCode = 75
        return
      }
    }
  } finally {
    if (engine) await engine.close()
  }
  const result = {settings:cfg, checkpoint:previous, rows, results:report(rows)}
  save(path.join(dir, stage + '.json'), result)
  if (stage === 'native') merge(load(path.join(dir, 'reference.json')), result)
  console.error(stage, JSON.stringify(result.results))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
