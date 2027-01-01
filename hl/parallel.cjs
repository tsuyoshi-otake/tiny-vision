// node hl/parallel.cjs <exe> <data> <pred/base> <fixed HL results> \
//   <fresh/data> <pred/new> <fresh HL results> <fresh/labels.json>
//
// Benchmark v26.2's production worker pool against the single-process detector.
// All photos, or STRIDE=25 for a 28-photo smoke test. Both
// runners stay alive and run sequentially on the same decoded RGBA bytes.
// Time native IPC as in compare.cjs. Time the full pool.run call for v26.2.
// Exclude JPEG decode, validation, model load and one warmup per detector.
'use strict'
const assert = require('node:assert/strict')
const {createHash} = require('node:crypto')
const {readFileSync: read} = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const sharp = require('sharp')
const Model = require('../release/tiny-vision-5k-v26.2.js')
const {createPool} = require('../photo-pool.cjs')
const {detector} = require('./pipe.cjs')

const args = process.argv.slice(2)
assert.equal(args.length, 8, 'Pass the executable, two sets of input and result directories, and fresh labels')
const [exe, fixedDir, fixedBase, fixedHL, freshDir, freshBase, freshHL, freshLabels] = args
const root = file => path.join(__dirname, '..', file)
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const bytes = read(root('release/vision-5k-v26.bin'))
const ref = JSON.parse(read(root('results/coco26.2.json'))).settings
assert.equal(hash(bytes), ref.weights)
assert.equal(hash(read(root('release/tiny-vision-5k-v26.2.js'))), ref.js[1])
const binary = read(exe)
const code = hash(binary)
const pose = JSON.parse(read(root('results/pose11-boxes.json')))
const fixed = pose.val8.concat(pose.check8)
const fresh = JSON.parse(read(freshLabels))
const stride = Number(process.env.STRIDE || 1), threads = 8
assert(Number.isInteger(stride) && stride > 0)
assert.equal(fixed.length, 500)
assert.equal(fresh.length, 200)

function sample(labels, dir, base, result) {
  const rows = []
  const totals = JSON.parse(read(path.join(result, 'totals.json')))
  assert.equal(totals.settings.executable, code, 'Results are for a different executable')
  for (let i = 0; i < labels.length; i += stride) {
    const {id, height} = labels[i]
    const key = String(id).padStart(12, '0')
    const split = labels === fresh ? 'fresh' : i < pose.val8.length ? 'val8' : 'check8'
    rows.push({id, height, i, split, jpg: path.join(dir, key + '.jpg'),
      baseline: path.join(base, key + '.json'), result: path.join(result, key + '.json')})
  }
  return rows
}

async function image(row) {
  const buffer = read(row.jpg)
  const source = read(row.baseline)
  const baseline = JSON.parse(source)
  const result = JSON.parse(read(row.result))
  const {data, info: {width, height}} = await sharp(buffer)
    .toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject: true})
  assert.equal(data.length, width * height * 4)
  assert.equal(height, row.height)
  assert.equal(result.source, hash(source))
  assert.equal(result.i, row.i)
  assert.equal(result.split, row.split)
  const jpeg = hash(buffer), rgba = hash(data)
  for (const prior of [baseline, result]) {
    assert.equal(prior.id, row.id)
    assert.equal(prior.jpeg, jpeg)
    assert.equal(prior.rgba, rgba)
    assert.equal(prior.w, width)
    assert.equal(prior.h, height)
  }
  assert.deepEqual(baseline.boxes, result.v262.boxes)
  return {args: [data, width, height], rgba, expected: {v262: baseline.boxes, hl: result.hl.boxes}}
}

function summary(rows) {
  function stats(model) {
    const ns = rows.map(r => r.ns[model]).sort((a, b) => a - b)
    const totalMs = ns.reduce((a, b) => a + b, 0) / 1e6
    const n = ns.length
    return {totalMs, meanMs: totalMs / n, medianMs: (ns[(n-1)>>1] + ns[n>>1]) / 2e6,
      p95Ms: ns[Math.ceil(.95 * n) - 1] / 1e6}
  }
  const v262 = stats('v262'), hl = stats('hl')
  return {images: rows.length, v262, hl, speedup: v262.totalMs / hl.totalMs}
}

async function main() {
  sharp.cache(false)
  sharp.concurrency(1)
  const photos = sample(fixed, fixedDir, fixedBase, fixedHL)
    .concat(sample(fresh, freshDir, freshBase, freshHL))
  assert.equal(new Set(photos.map(row => row.id)).size, Math.ceil(500/stride) + Math.ceil(200/stride))
  const model = new Model(bytes)
  assert(model.kernels)
  const errors = [], rows = []
  const pool = createPool(bytes, {threads, model, onError: err => errors.push(err.message)})
  const native = detector(exe)
  const runners = {
    async v262(data, w, h) {
      const start = process.hrtime.bigint()
      const boxes = await pool.run(data, w, h)
      const ns = Number(process.hrtime.bigint() - start)
      return {boxes, ns}
    },
    hl: native.run
  }
  const watchdog = setTimeout(() => native.kill(), 120000)
  try {
    for (const [index, row] of photos.entries()) {
      const {args, expected, rgba} = await image(row)
      const ns = {}
      const order = index % 2 ? ['hl', 'v262'] : ['v262', 'hl']
      async function run(key) {
        watchdog.refresh()
        const trial = await runners[key](...args)
        assert.deepEqual(errors, [], 'Worker pool errors')
        assert.deepEqual(trial.boxes, expected[key], key + ' mismatch on ' + row.id)
        assert.equal(hash(args[0]), rgba, 'RGBA was modified')
        return trial.ns
      }
      if (index === 0) for (const key of order) await run(key)
      for (const key of order) ns[key] = await run(key)
      rows.push({id: row.id, i: row.i, split: row.split, first: order[0], ns})
      console.error(index + 1, row.split, row.id, JSON.stringify(ns))
    }
    await native.finish()
  } finally {
    clearTimeout(watchdog)
    native.kill()
    await pool.close()
  }
  const settings = {node: process.version, sharp: sharp.versions.sharp,
    platform: process.platform, arch: process.arch, cpu: os.cpus()[0].model.trim(),
    availableParallelism: os.availableParallelism(), threads, stride,
    warmupId: photos[0].id, repeats: 1, order: 'alternate; v26.2 first on even indices',
    v262: 'persistent photo-pool.cjs, up to 8 lanes', hl: 'persistent process, pipes included',
    weights: ref.weights, js: ref.js[1], pool: hash(read(root('photo-pool.cjs'))),
    executable: code, bytes: binary.length, script: hash(read(__filename)),
    pipe: hash(read(require.resolve('./pipe.cjs')))}
  const results = {fixed: summary(rows.filter(row => row.split !== 'fresh')),
    fresh: summary(rows.filter(row => row.split === 'fresh')), combined: summary(rows)}
  console.log(JSON.stringify({settings, identicalToSavedResults: rows.length, results, rows}, null, 2))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
