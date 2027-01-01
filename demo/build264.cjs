// From the repository root: node demo/build264.cjs [--pages]
// v26.2's package, build scripts, sample list and UI are frozen for replay.
// Reuse that build and its public asset checks, then swap in the measured JS.
'use strict'
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {createHash} = require('node:crypto')
const {execFileSync} = require('node:child_process')
const read = path => fs.readFileSync(path,'utf8')
const sha = data => createHash('sha256').update(data).digest('hex')
const engine = read('release/tiny-vision-5k-v26.4.js')
const weights = fs.readFileSync('release/vision-5k-v26.bin')
assert.equal(sha(engine),'0b850a96486f531597e4bd1b587f0e3148f3352ec81e5084126b64f000cda37c')
assert.equal(sha(weights),'5ad092b354779437e79cf725d6ab9710379a028a910933ea8420e8c8d498fb27')
assert.equal(weights.length,5000)
// Count the shipped UTF-8 source, not an alternative serialization of the rule.
// The function includes its internal line breaks, but no trailing newline.
const order = engine.match(/^function photoOrder\(p,w,h\)\{[\s\S]*?^\}/m)[0]
const decision = order.match(/^ return (.+)$/m)[1]
const [cut, left, right] = decision.match(/<=(\d+)\?(\[[\d,]+\]):(\[[\d,]+\])$/).slice(1)
const bytes = text => Buffer.byteLength(text,'utf8')
const literals = bytes(cut) + bytes(left) + bytes(right)
const hlNote = '<p id="hl-rule"><strong>HLの学習済み探索規則は、モデルの5 KB（5,000 B）に含まれません。</strong> ' +
  '推論用JavaScriptに含まれる <code>photoOrder</code> 関数は、横方向の明暗差の計算を含めて <b>' + bytes(order) + ' B</b> です。</p>' +
  '<p>このうち、探索順を選ぶ判定式は <b>' + bytes(decision) + ' B</b> です。その中で、しきい値 <code>' + cut +
  '</code> と2通りの探索順 <code>' + left + '</code>、<code>' + right + '</code> の記述が計 <b>' + literals +
  ' B</b> を占めます。いずれも配布用ソースをUTF-8で数えた値です。</p>'
const base = read('release/tiny-vision-5k-v26.2.js')
const pages = process.argv.includes('--pages')
const run = (...args) => execFileSync(process.execPath,args,{stdio:'inherit'})
if(pages){
  run('build.cjs','--pages')
  run('eval/pages.cjs')
  assert.equal(read('release/tiny-vision-5k-v26.2.js'),base)
}
function publish(input,output,gallery){
  const original = read(input)
  assert.equal(original.split(base).length,2)
  const html = original.replaceAll('5K v26.2','5K v26.4 HL')
    .replaceAll('4通り','最大4通り')
    .replace(/<ul class="allocation">[\s\S]*?<\/ul>/, list => list + hlNote)
    .replace(base,()=>engine)
  const breakdown = html.match(/<details id="model-size">[\s\S]*?<\/details>/)[0]
  assert.equal(breakdown.split(hlNote).length,2)
  assert.equal(html.split(engine).length,2)
  assert(html.includes('<title>tiny-vision 5K v26.4 HL | 5,000 B</title>'))
  assert(html.includes('class="version">5K v26.4 HL</b>'))
  assert(!html.includes('v26.2') && !html.includes('試作版'))
  const bundle = page => JSON.parse(page.split('const bundle=')[1].split(';\n')[0])
  const data = bundle(html)
  assert.deepEqual(data,bundle(original))
  assert.equal(data.pages,gallery)
  assert.deepEqual(data.scenes.map(s=>s.key),gallery?['crossing','qfront','station','rain']:[])
  assert.deepEqual(Buffer.from(data.model,'base64'),weights)
  const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)]
  assert.equal(scripts.length,2)
  new Function(scripts.map(s=>s[1]).join('\n'))
  fs.writeFileSync(output,html)
  console.log(output,Buffer.byteLength(html),sha(html))
}
publish('release/tiny-vision-5k-v26.2.html','release/tiny-vision-5k-v26.4.html',false)
if(pages) publish('public/index.html','public/index.html',true)
