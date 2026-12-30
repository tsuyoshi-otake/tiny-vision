// Run after "npm run pages". Only the public examples may enter this build.
const assert=require('node:assert/strict'),fs=require('node:fs'),hash=require('node:crypto')
const read=p=>fs.readFileSync(p)
const html=read('public/index.html').toString()
const data=JSON.parse(html.split('const bundle=')[1].split(';\n')[0])
assert(data.pages)
assert.deepEqual(Buffer.from(data.model,'base64'),read('release/vision-3k-v8.bin'))
assert.equal(Buffer.from(data.model,'base64').length,3026)
assert.deepEqual(data.scenes.map(s=>s.key),['crossing','qfront','station','rain'])
assert(data.scenes[0].video)
assert(!data.gallery.crossing)
assert.doesNotMatch(html,/data:image\/(?:webp|jpeg|png);base64,/)
for(const row of data.scenes){
 assert(row.author&&row.license&&row.title)
 assert.equal(row.img,'samples/'+row.key+'.webp')
 assert.deepEqual(read(row.img),read('public/'+row.img))
 if(!row.video)assert.equal(data.gallery[row.key].source,hash.createHash('sha256').update(read(row.img)).digest('hex'))
}
for(const t of ['mp4','webm']){
 const name='samples/crossing.'+t
 assert.deepEqual(read(name),read('public/'+name))
}
assert.equal(fs.readdirSync('public/samples').length,6)
assert(fs.existsSync('public/.nojekyll'))
console.log('Verified public gallery, both video formats, YOLO overlays and v8 model.')
