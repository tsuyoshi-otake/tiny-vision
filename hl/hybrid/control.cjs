// Accuracy-only control for the hybrid comparison. Run after benchmark.sh ... prepare:
// node hl/hybrid/control.cjs FIXED FRESH4 FRESH5 OUT [PREVIOUS_EXPERIMENT]
// OUT/{fixed,fresh,unseen}/base holds verified v26.2 records. Only OUT/control/
// is written. The optional last argument enables additional direct comparison
// against every saved round-4 detection. Their canonical hashes are always checked.
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const {createHash} = require('node:crypto')
const sharp = require('sharp')
const {detector} = require('../pipe.cjs')

const [fixed, fresh4, fresh5, out, previous] = process.argv.slice(2)
assert(out, 'Pass FIXED FRESH4 FRESH5 OUT [PREVIOUS_EXPERIMENT]')
const root = path.resolve(__dirname, '../..')
const dest = path.join(out, 'control')
const read = fs.readFileSync
const load = file => JSON.parse(read(file))
const sha = data => createHash('sha256').update(data).digest('hex')
const digest = value => sha(JSON.stringify(value))
const exe = path.join(root, 'hl/large/person')
const binary = read(exe)
const sha256 = sha(binary)
assert.equal(sha256, 'e45748a6a5612b751e7dbf668f315d24637fa93dd01c22b46ecd65917362c682')
assert.equal(binary.length, 333376)
const earlier = load(path.join(root, 'hl/large/results/accuracy.json')).results
const controls = {
  fixed: '2819dff7aaf9f234c3846226186cd42cb119772cad8cd45ba1d30be3aecff2d4',
  fresh: '59258612aad6c63926e8193e7c944a7f84d7e1bffbd3af483c9031875abc2e65'
}
const baselines = {
  fixed: 'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac',
  fresh: '9fe1db1ec8a621d566bb7052aecb458828d6a5276f05a1e7655e54e8529479bf',
  unseen: '4e562e0d12ec28d3548a4d73e7ae96d30908ccefe061648abf84f088b5fa8621'
}
const settings = {
  executable: 'hl/large/person', bytes: binary.length, sha256,
  node: process.version, sharp: sharp.versions.sharp, iou: .5,
  script: sha(read(__filename)), pipe: sha(read(require.resolve('../pipe.cjs'))),
  labels: {}, detections: {}
}

function cohort(split) {
  const extra = split !== 'fixed'
  const source = extra ? (split === 'fresh' ? fresh4 : fresh5) : path.join(root, 'corpus')
  const dir = extra ? path.join(source, 'data') : fixed
  const reference = path.join(root, 'hl', split === 'fresh' ? 'holdout4' : 'holdout5')
  const labelFile = extra ? path.join(source, 'labels.json') : path.join(root, 'results/pose11-boxes.json')
  const labels = load(labelFile)
  settings.labels[split] = sha(read(labelFile))
  if (extra) {
    assert.equal(settings.labels[split], sha(read(path.join(reference, 'labels.json'))))
    assert.equal(sha(read(path.join(source, 'fresh.csv'))), sha(read(path.join(reference, 'fresh.csv'))))
  } else {
    assert.equal(settings.labels[split], '16cb2577d840f860434a45f3f38c0eda44d76b69036657cad50918785a990328')
  }
  const images = []
  for (const part of extra ? ['fresh'] : ['val8', 'check8']) {
    const group = extra ? labels : labels[part]
    const csv = read(path.join(source, part + '.csv'), 'utf8').trim().split(/\r?\n/).slice(1)
    assert.equal(csv.length, group.length)
    group.forEach((g, i) => {
      const [id, jpeg] = csv[i].split(',')
      assert.equal(+id, g.id)
      const key = String(g.id).padStart(12, '0')
      const base = load(path.join(out, split, 'base', key + '.json'))
      assert.equal(base.id, g.id)
      assert.equal(base.jpeg, jpeg)
      assert.equal(base.h, g.height)
      if (g.width !== undefined) assert.equal(base.w, g.width)
      images.push({g, key, base, file: path.join(dir, key + '.jpg')})
    })
  }
  assert.equal(images.length, {fixed:500, fresh:200, unseen:115}[split])
  assert.equal(digest(images.map(({base:b}) => [b.id,b.jpeg,b.rgba,b.w,b.h,b.boxes])), baselines[split])
  return images
}

// Match in detector order, including negative scores, as in hl/compare.cjs.
// Each GT can be matched only once. Ignored boxes apply only after GT matching.
function iou({x,y,w,h}, [u,v,a,b]) {
  const z = Math.max(0, Math.min(x+w,u+a)-Math.max(x,u)) * Math.max(0, Math.min(y+h,v+b)-Math.max(y,v))
  return z / (w*h+a*b-z || 1)
}

function count({gt, ignore}, boxes) {
  const taken = new Set()
  let ignored = 0
  for (const box of boxes) {
    let best = -1, high = .5
    gt.forEach((g,i) => {
      const score = iou(box, g)
      if (!taken.has(i) && score >= high) { best = i; high = score }
    })
    if (best >= 0) taken.add(best)
    else if (ignore.some(g => iou(box,g) >= .5)) ignored++
  }
  const tp = taken.size
  return {people:gt.length, tp, fp:boxes.length-tp-ignored, fn:gt.length-tp, ignored}
}

function summary(rows) {
  const sum = k => rows.reduce((total, r) => total+r[k], 0)
  const tp = sum('tp'), fp = sum('fp'), fn = sum('fn')
  assert.equal(tp+fn, sum('people'))
  return {images:rows.length, people:tp+fn, tp, fp, fn, ignored:sum('ignored'),
    precision:tp/(tp+fp || 1), recall:tp/(tp+fn || 1), f1:2*tp/(2*tp+fp+fn || 1)}
}

async function main() {
  sharp.concurrency(1)
  sharp.cache(false)
  const records = [], results = {}
  const engine = detector(exe)
  try {
    for (const split of ['fixed','fresh','unseen']) {
      const detections = [], rows = []
      for (const {g, key, base:b, file} of cohort(split)) {
        const bytes = read(file)
        assert.equal(sha(bytes), b.jpeg)
        const {data, info} = await sharp(bytes).toColourspace('srgb').ensureAlpha()
          .raw().toBuffer({resolveWithObject:true})
        assert.equal(info.width, b.w)
        assert.equal(info.height, b.h)
        assert.equal(data.length, b.w*b.h*4)
        assert.equal(sha(data), b.rgba)
        const {boxes} = await engine.run(data, b.w, b.h)
        detections.push([g.id,b.jpeg,b.rgba,boxes])
        const row = {split, id:g.id, ...count(g,boxes)}
        if (controls[split] && previous) {
          const old = load(path.join(previous, split, 'large', key + '.json'))
          assert.deepEqual([old.id, old.jpeg, old.rgba, old.hl.boxes], detections.at(-1))
          for (const k of ['people','tp','fp','ignored']) assert.equal(row[k], old.hl[k])
        }
        rows.push(row)
      }
      results[split] = summary(rows)
      settings.detections[split] = digest(detections)
      if (controls[split]) {
        assert.equal(settings.detections[split], controls[split], 'Prior detections changed')
        const old = earlier[split]
        for (const k of ['images','people']) assert.equal(results[split][k], old[k])
        for (const k of ['tp','fp','fn','ignored','precision','recall','f1'])
          assert.equal(results[split][k], old.large[k])
      }
      records.push(...rows)
    }
    await engine.finish()
  } finally { engine.kill() }
  assert.equal(records.length, 815)
  assert.equal(new Set(records.map(r => r.id)).size, 815)
  results.combined = summary(records)
  const keys = ['split','id','people','tp','fp','fn','ignored']
  const lines = [keys.join(','), ...records.map(r => keys.map(k => r[k]).join(','))]
  fs.mkdirSync(dest, {recursive:true})
  fs.writeFileSync(path.join(dest, 'per-image.csv'), lines.join('\n')+'\n')
  fs.writeFileSync(path.join(dest, 'accuracy.json'), JSON.stringify({settings,results},null,2)+'\n')
  console.log('HL control verified on 815 unique photos including 700 previous outputs.')
}
main().catch(e => { console.error(e); process.exitCode = 1 })
