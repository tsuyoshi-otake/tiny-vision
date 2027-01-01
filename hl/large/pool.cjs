// Run via benchmark.sh. At each frame all live detectors see the same RGBA.
// Times include IPC and output transfer. Decoding, hashes, warmups, assertions
// and checkpoint writes are outside timing. Reuse the archived v26.2 pool
// times only on the fixed 500, where every source hash and image ID matches.
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const {createHash} = require('node:crypto')
const sharp = require('sharp')
const Model = require('../../release/tiny-vision-5k-v26.2.js')
const {createPool} = require('../../photo-pool.cjs')
const {detector} = require('../pipe.cjs')

const [fixed, fresh4, out, stage] = process.argv.slice(2)
const fresh = stage === 'fresh'
assert(fresh || stage === 'fixed')
const dir = path.join(out, stage)
const bench = path.join(out, 'bench')
const checkpoints = path.join(bench, stage)
const images = fresh ? path.join(fresh4, 'data') : fixed
const labelFile = fresh ? path.join(fresh4, 'labels.json') : 'results/pose11-boxes.json'
const read = fs.readFileSync
const load = file => JSON.parse(read(file))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const sha = file => hash(read(file))
const digest = obj => hash(JSON.stringify(obj))
const labels = load(labelFile)
const items = fresh ? labels : labels.val8.concat(labels.check8)
assert.equal(items.length, fresh ? 200 : 500)
assert.equal(new Set(items.map(row => row.id)).size, items.length)
const weights = read('release/vision-5k-v26.bin')
const ref = load('results/coco26.2.json').settings
const js = sha('release/tiny-vision-5k-v26.2.js')
assert.equal(hash(weights), ref.weights)
assert.equal(js, ref.js[1])
const affinity = read('/proc/self/status').toString().match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
assert.equal(affinity, '0-7')
const programs = {tiny:'hl/round2/person', wide:'hl/wide/person', large:'hl/large/person'}
const models = ['v262', ...Object.keys(programs)]
const active = fresh ? models : Object.keys(programs)
const cfg = {
  stage, active, node:process.version, sharp:sharp.versions.sharp, platform:process.platform,
  arch:process.arch, cpu:os.cpus()[0].model.trim(), affinity, repeats:1,
  warmup:'once per active model on the first frame of each batch',
  v262Timing:fresh ? 'live, persistent 8-lane pool' : 'archived 8-lane pool, separate pass',
  script:sha(__filename), pipe:sha('hl/pipe.cjs'), pool:sha('photo-pool.cjs'),
  js, weights:ref.weights, labels:sha(labelFile), inputs:{}, executables:{}
}

// All six permutations for three runners. For four, every runner occupies
// each position once per block of four. Each directed adjacency occurs once.
function order(i) {
  const schedule = fresh ?
    [[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]] :
    [[0,1,2],[1,2,0],[2,0,1],[2,1,0],[1,0,2],[0,2,1]]
  return schedule[i % schedule.length].map(j => active[j])
}

function save(file, value) {
  const tmp = file + '.tmp'
  fs.writeFileSync(tmp, JSON.stringify(value) + '\n')
  fs.renameSync(tmp, file)
}

function archivalRows() {
  const file = 'hl/wide/results/reference.json'
  const result = load(file)
  const {settings, rows} = result
  cfg.reference = sha(file)
  assert.equal(cfg.reference, '65b6b12f3a819fe8df6bbc306218df34aa9b70ec556f15b8826b53ebbced2d41')
  assert.equal(settings.stage, 'reference')
  assert.equal(settings.threads, 8)
  for (const key of ['weights','js','pool','node','sharp','affinity','cpu'])
    assert.equal(settings[key], cfg[key], 'Incompatible pool reference: ' + key)
  assert.equal(settings.labels.fixed, cfg.labels)
  assert.equal(rows.length, 700)
  const chain = rows.reduce((prev, row) => digest([prev, row]), digest(settings))
  assert.equal(chain, result.checkpoint)
  return rows.slice(0, 500)
}

// A lane hash covers every byte of compare.cjs output, including the
// baseline record's hash and both complete detection lists.
function ledger(name, exe) {
  const folder = path.join(dir, name)
  const {settings:s} = load(path.join(folder, 'totals.json'))
  assert.equal(s.executable, sha(exe))
  assert.equal(s.bytes, read(exe).length)
  assert.equal(s.executable, read(path.join(path.dirname(exe), 'results/frozen.sha256'))
    .toString().trim().split(/\s+/)[0], name)
  for (const k of ['js','weights','labels','pipe','node','sharp']) assert.equal(s[k], cfg[k], name+' '+k)
  assert.equal(s.script, sha('hl/compare.cjs'))
  cfg.executables[name] = {sha256:s.executable, bytes:s.bytes}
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
  assert.equal(entries.length, items.length)
  cfg.inputs[name] = digest(entries)
  return (file, index) => {
    const bytes = read(path.join(folder, file))
    assert.equal(hash(bytes), entries[index], file)
    return JSON.parse(bytes)
  }
}

async function image(i, data, decode) {
  const {id, height, width} = items[i]
  const split = fresh ? 'fresh' : i < labels.val8.length ? 'val8' : 'check8'
  const key = String(id).padStart(12, '0')
  const source = read(path.join(dir, 'base', key + '.json'))
  const base = JSON.parse(source)
  assert.equal(base.id, id)
  assert.equal(base.h, height)
  if (width !== undefined) assert.equal(base.w, width)
  const jpeg = read(path.join(images, key + '.jpg'))
  assert.equal(hash(jpeg), base.jpeg)
  const expected = {v262:base.boxes}
  for (const [name, lookup] of Object.entries(data)) {
    const r = lookup(key + '.json', i)
    assert.equal(r.id, id)
    assert.equal(r.split, split)
    assert.equal(r.i, i)
    assert.equal(r.source, hash(source))
    for (const k of ['jpeg','rgba','w','h']) assert.equal(r[k], base[k])
    assert.deepEqual(r.v262.boxes, base.boxes)
    expected[name] = r.hl.boxes
  }
  const fields = {id, split, i, rgba:base.rgba, order:order(i)}
  if (!decode) return {fields}
  const frame = await sharp(jpeg).toColourspace('srgb').ensureAlpha().raw()
    .toBuffer({resolveWithObject:true})
  assert.equal(frame.info.width, base.w)
  assert.equal(frame.info.height, base.h)
  assert.equal(frame.data.length, base.w*base.h*4)
  assert.equal(hash(frame.data), base.rgba)
  return {args:[frame.data, base.w, base.h], expected, fields}
}

function start() {
  const errors = []
  let pool
  if (fresh) {
    const model = new Model(weights)
    assert(model.kernels)
    pool = createPool(weights, {threads:8, model, onError:e => errors.push(e.message)})
  }
  const procs = Object.fromEntries(Object.entries(programs).map(([m,e]) => [m,detector(e)]))
  const kill = () => Object.values(procs).forEach(p => p.kill())
  const watchdog = setTimeout(kill, 120000)
  async function run({fields, args, expected}) {
    const ns = {}
    for (const name of fields.order) {
      watchdog.refresh()
      let boxes
      if (name === 'v262') {
        const start = process.hrtime.bigint()
        boxes = await pool.run(...args)
        ns[name] = Number(process.hrtime.bigint() - start)
      } else {
        const result = await procs[name].run(...args)
        ns[name] = result.ns
        boxes = result.boxes
      }
      assert.deepEqual(errors, [])
      assert.deepEqual(boxes, expected[name], name + ' output mismatch: ' + fields.id)
      assert.equal(hash(args[0]), fields.rgba)
    }
    return ns
  }
  async function close() {
    try {
      for (const p of Object.values(procs)) await p.finish()
    } finally {
      clearTimeout(watchdog)
      kill()
      await pool?.close()
    }
  }
  return {run, close}
}

function stats(rows, name) {
  const times = rows.map(r => r.ns[name]).sort((a,b) => a-b)
  const totalMs = times.reduce((a,b) => a+b, 0)/1e6, n = times.length
  return {totalMs, meanMs:totalMs/n, medianMs:(times[(n-1)>>1]+times[n>>1])/2e6,
    p95Ms:times[Math.ceil(n*.95)-1]/1e6}
}

function summarize(rows) {
  const [v262, tiny, wide, large] = models.map(m => stats(rows, m))
  const faster = key => rows.filter(row => row.ns.large < row.ns[key]).length
  return {images:rows.length, v262, tiny, wide, large,
    v262SeparatePass:!fresh, tinyVsV262:v262.totalMs/tiny.totalMs,
    wideVsV262:v262.totalMs/wide.totalMs, largeVsV262:v262.totalMs/large.totalMs,
    largeVsTiny:tiny.totalMs/large.totalMs, largeVsWide:wide.totalMs/large.totalMs,
    largeFasterThanTiny:faster('tiny'), largeFasterThanWide:faster('wide')}
}

async function main() {
  sharp.cache(false)
  sharp.concurrency(1)
  fs.mkdirSync(checkpoints, {recursive:true})
  const data = Object.fromEntries(Object.entries(programs).map(([m,e]) => [m,ledger(m,e)]))
  const archive = fresh ? null : archivalRows()
  const settings = path.join(checkpoints, 'settings.json')
  if (fs.existsSync(settings)) assert.deepEqual(load(settings), cfg, 'Changed measurement inputs')
  else save(settings, cfg)
  let previous = digest(cfg), engine, measured = 0, gap = false
  const rows = []
  const batch = fresh ? 25 : 500
  try {
    for (let i = 0; i < items.length; i++) {
      const file = path.join(checkpoints, String(i).padStart(3, '0') + '.json')
      const cached = fs.existsSync(file)
      const frame = await image(i, data, !cached)
      if (archive) {
        for (const k of ['id','split','i','rgba']) assert.equal(archive[i][k], frame.fields[k])
      }
      let rec
      if (cached) {
        assert(!gap, 'Gap in checkpoint chain')
        rec = load(file)
        for (const k in frame.fields) assert.deepEqual(rec.row[k], frame.fields[k])
      } else {
        gap = true
        const warmup = !engine
        if (warmup) {
          engine = start()
          await engine.run(frame)
        }
        const ns = await engine.run(frame)
        if (archive) ns.v262 = archive[i].ns.v262
        const row = {...frame.fields, warmup, ns}
        rec = {row, sha256:digest([previous, row])}
        measured++
      }
      assert.equal(rec.sha256, digest([previous, rec.row]))
      if (archive) assert.equal(rec.row.ns.v262, archive[i].ns.v262)
      for (const key of models) assert(Number.isSafeInteger(rec.row.ns[key]) && rec.row.ns[key] > 0)
      if (!cached) {
        save(file, rec)
        console.log(JSON.stringify(rec))
      }
      previous = rec.sha256
      rows.push(rec.row)
      if (!cached && (measured % 10 === 0 || measured === 1))
        console.error(stage, i+1, 'of', items.length, 'RSS MiB', Math.round(process.memoryUsage.rss()/2**20))
      if (measured >= batch && rows.length < items.length) {
        process.exitCode = 75
        return
      }
    }
  } finally {
    if (engine) await engine.close()
  }
  const results = {[stage]:summarize(rows)}
  save(path.join(bench, stage + '.json'), {settings:cfg, checkpoint:previous, rows, results})
  console.error(JSON.stringify(results))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
