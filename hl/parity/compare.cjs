// From the repository root:
// taskset -c 0-7 node hl/parity/compare.cjs --out /tmp/exp263 [--start 0 --end 540 --batch 20 --threads 8]
// Indices [0,500) are fixed, [500,540) fresh. Every tenth fixed image and
// all fresh images are measured live in alternating order. Other fixed images
// are candidate-only measurements checked against pinned v26.2 outputs.
// A new process owns every batch, including both worker pools. Resume with
// the same inputs and settings. Every cached frame is checked before reuse.
'use strict'
const assert = require('node:assert/strict')
const {spawnSync} = require('node:child_process')
const {createHash} = require('node:crypto')
const fs = require('node:fs'), os = require('node:os'), path = require('node:path')
const options = {out:'/tmp/exp263', fixed:'../data', fresh:'../fresh263', base:'../exp6/fixed/base',
  start:'0', end:'540', batch:'20', threads:'8'}
const {values:args} = require('node:util').parseArgs({options:Object.fromEntries(
  Object.entries(options).map(([k,v]) => [k,{type:'string',default:v}]))})
const [start,end,batch,threads] = ['start','end','batch','threads'].map(k => Number(args[k]))
assert([start,end,batch,threads].every(Number.isSafeInteger))
assert(0<=start && start<end && end<=540 && batch>0 && threads>0)
const root = path.resolve(__dirname,'../..')
const read = fs.readFileSync, load = p => JSON.parse(read(p))
const sha = b => createHash('sha256').update(b).digest('hex')
const hash = o => sha(JSON.stringify(o))
const key = id => String(id).padStart(12,'0')
const extra = path.join(root,'hl/holdout263')
const checked = ['photo-pool.cjs','release/tiny-vision-5k-v26.2.js','release/vision-5k-v26.bin',
  'hl/parity/photo-pool.cjs','hl/parity/tiny-vision-5k-v26.3.js','hl/parity/compare.cjs',
  'results/pose11-boxes.json','corpus/val8.csv','corpus/check8.csv',
  'hl/holdout263/labels.json','hl/holdout263/fresh.csv']
const hashes = Object.fromEntries(checked.map(k => [k,sha(read(path.join(root,k)))]))
const original = load(path.join(root,'results/coco26.2.json')).settings
assert.equal(hashes[checked[0]],'82f599f4f9bbe1c5c710b5e92b95df58a0248f6fac2cbd08384b060aa7e4757f')
assert.equal(hashes[checked[1]],original.js[1])
assert.equal(hashes[checked[2]],original.weights)
for (const f of ['labels.json','fresh.csv'])
  assert.equal(sha(read(path.join(args.fresh,f))),sha(read(path.join(extra,f))))
const settings = {hashes,threads,batch,node:process.version,sharp:require('sharp').versions.sharp,
  cpu:os.cpus()[0].model.trim(),platform:process.platform,arch:process.arch,
  affinity:process.platform==='linux'?read('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1]:null,
  stride:10,baseline:'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac'}
const signature = hash(settings)
const labels = load(path.join(root,'results/pose11-boxes.json'))
const items = []
for (const split of ['val8','check8','fresh']) {
  const fresh = split==='fresh', list = fresh ? load(path.join(extra,'labels.json')) : labels[split]
  const csv = read(path.join(fresh?extra:path.join(root,'corpus'),split+'.csv'),'utf8')
    .trim().split(/\r?\n/).slice(1)
  assert.equal(list.length,csv.length)
  list.forEach((g,i) => {
    const cols = csv[i].split(','), id = g.id
    assert.equal(+cols[0],id)
    const group = fresh ? cols.at(-1) : 'people'
    assert.equal(group,fresh && i>=30 ? 'background':'people')
    assert(group==='people' ? g.gt.length>0 : !g.gt.length && !g.ignore.length)
    const base = fresh ? null : load(path.join(args.base,key(id)+'.json'))
    if (base) {
      assert.equal(base.jpeg,cols[1])
      assert.equal(base.id,id)
      assert.equal(base.h,g.height)
    }
    items.push({id,split,group,jpeg:cols[1],base,g})
  })
}
assert.equal(items.length,540)
assert.equal(new Set(items.map(r => r.id)).size,540)
assert.equal(hash(items.slice(0,500).map(({base:b}) => [b.id,b.jpeg,b.rgba,b.w,b.h,b.boxes])),settings.baseline)

function save(file,value) {
  const tmp = file+'.'+process.pid+'.tmp'
  fs.writeFileSync(tmp,JSON.stringify(value)+'\n')
  fs.renameSync(tmp,file)
}

async function runBatch() {
  const sharp = require('sharp')
  sharp.concurrency(1)
  sharp.cache(false)
  const weights = read(path.join(root,'release/vision-5k-v26.bin'))
  const engines = {}, errors = []
  const factories = {candidate:require('./photo-pool.cjs'),v262:require('../../photo-pool.cjs')}
  async function run(name,buf,w,h,rgba) {
    const pool = engines[name] ??= factories[name].createPool(Buffer.from(weights),
      {threads,onError:e => errors.push(e.message)})
    const before = process.cpuUsage(), t = process.hrtime.bigint()
    const boxes = await pool.run(buf,w,h)
    const ns = Number(process.hrtime.bigint()-t), cpu = process.cpuUsage(before)
    assert.deepEqual(errors,[])
    assert.equal(sha(buf),rgba,'RGBA input was modified')
    assert(Array.isArray(boxes) && boxes.every(b => b.label==='person' && b.w>0 && b.h>0 &&
      [b.x,b.y,b.w,b.h,b.score].every(Number.isFinite)))
    return {boxes:structuredClone(boxes),ns,cpuUs:cpu.user+cpu.system}
  }
  try {
    for (let i=start;i<end;i++) {
      const {id,split,group,jpeg,base,g} = items[i]
      const bytes = read(path.join(base?args.fixed:path.join(args.fresh,'data'),key(id)+'.jpg'))
      assert.equal(sha(bytes),jpeg,key(id))
      const {data,info:{width:w,height:h}} = await sharp(bytes).toColourspace('srgb')
        .ensureAlpha().raw().toBuffer({resolveWithObject:true})
      const rgba = sha(data)
      assert.equal(h,g.height)
      assert.equal(w,base?.w ?? g.width)
      assert.equal(data.length,w*h*4)
      if (base) assert.equal(rgba,base.rgba,key(id))
      const paired = !base || i%settings.stride===0
      const order = !paired ? ['candidate'] : (base?i/settings.stride:i-500)%2 ?
        ['candidate','v262'] : ['v262','candidate']
      const fields = {signature,i,id,split,group,jpeg,rgba,w,h,order}
      const file = path.join(args.out,key(id)+'.json')
      if (fs.existsSync(file)) {
        const {row,sha256} = load(file)
        assert.equal(hash(row),sha256,file)
        for (const k in fields) assert.deepEqual(row[k],fields[k],file)
        assert.deepEqual(row.candidate.boxes,base?.boxes ?? row.v262.boxes,file)
        if (paired) assert.deepEqual(row.v262.boxes,row.candidate.boxes,file)
        continue
      }
      const row = {...fields,warmup:[]}, warm = {}
      for (const name of order) if (!engines[name]) {
        warm[name] = await run(name,data,w,h,rgba)
        row.warmup.push(name)
      }
      for (const name of order) {
        row[name] = await run(name,data,w,h,rgba)
        if (warm[name]) assert.deepEqual(row[name].boxes,warm[name].boxes,key(id)+' warmup')
      }
      assert.deepEqual(row.candidate.boxes,base?.boxes ?? row.v262.boxes,key(id)+' candidate mismatch')
      if (paired) assert.deepEqual(row.v262.boxes,row.candidate.boxes,key(id)+' live mismatch')
      save(file,{row,sha256:hash(row)})
      console.log(i,id,'identical',order.join('/'),(row.candidate.ns/1e6).toFixed(2),'ms')
    }
  } finally { await Promise.all(Object.values(engines).map(p => p.close())) }
}

async function main() {
  fs.mkdirSync(args.out,{recursive:true})
  const file = path.join(args.out,'settings.json')
  if (!fs.existsSync(file)) save(file,{settings,signature})
  assert.deepEqual(load(file),{settings,signature},'Changed inputs, script or runtime. Use a new OUT.')
  if (end-start<=batch) return runBatch()
  for (let i=start;i<end;i+=batch) {
    const params = {...args,start:String(i),end:String(Math.min(i+batch,end))}
    const result = spawnSync(process.execPath,[__filename,...Object.entries(params).flatMap(([k,v])=>['--'+k,v])],
                             {stdio:'inherit'})
    if (result.error) throw result.error
    if (result.status!==0) throw Error('Batch beginning at '+i+' failed: '+(result.signal||result.status))
  }
}
main().catch(e=>{ console.error(e);process.exitCode=1 })
