// Rebuild the T27H experiment from the measured T27M engine and HL search.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sha=bytes=>require('node:crypto').createHash('sha256').update(bytes).digest('hex')
const read=name=>fs.readFileSync(path.join(__dirname,name))
function write(name,data){
 fs.writeFileSync(path.join(__dirname,name),data)
 console.log(name,Buffer.byteLength(data),sha(data))
}
const base=read('../../release/vision-5k-v26.bin')
const engine=read('../sprint/tiny-vision-5k-v26.4.js').toString()
assert.equal(sha(base),'5ad092b354779437e79cf725d6ab9710379a028a910933ea8420e8c8d498fb27')
assert.equal(sha(engine),'0b850a96486f531597e4bd1b587f0e3148f3352ec81e5084126b64f000cda37c')
const {policy}=JSON.parse(read('../sprint/results/search.json'))
const samples=Number(engine.match(/function photoOrder[^]*?for\(let i=1;i<=(\d+);i\+\+\)/)[1])
const bytes=require('./pack.cjs')(base,policy,samples)
let js=engine.replaceAll('T27M','T27H')
function change(from,to){
 assert(from.length&&js.split(from).length===2,from)
 js=js.replace(from,()=>to)
}
change(js.slice(js.indexOf('// One split selected'),js.indexOf('// Only the optional third head')),read('policy.js')+'\n\n')
change('0x5432374d','0x54323748')
change('const [ratio,limit,cap]=b.subarray(4839,4842)','const {settings,policy}=readPhotoSettings(b)\n const [ratio,limit,cap]=settings')
change('Array.from(b.subarray(4842,4862))','settings.slice(3,23)')
change('b.subarray(4862,4869)','settings.slice(23)')
change('return {head,ratio:ratio/100,','return {policy,head,ratio:ratio/100,')
assert.equal(js.split('photoOrder(p,w,h)').length,3)
js=js.replaceAll('photoOrder(p,w,h)','photoOrder(p,w,h,c.policy)')
assert(!js.includes('0x5432374d')&&!js.includes('<=26?[1,4,2,3]'))
write('vision-5k-v26.5.bin',bytes)
write('tiny-vision-5k-v26.5.js',js)
write('photo-pool.cjs',read('../sprint/photo-pool.cjs').toString().replace('v26.4.js','v26.5.js'))
