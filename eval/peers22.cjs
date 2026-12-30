'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const read=file=>fs.readFileSync(file)
const src=read('release/tiny-vision-5k-v22.js')
const {TinyVision,peerScore22,peerVector22,peers22}=Function('module',src+
 ';return {TinyVision,peerScore22,peerVector22,peers22}')()
const file=read('release/vision-5k-v22.bin'),raw=read('person/peers22.bin')
assert.equal(file.length,4827)
assert.equal(raw.length,102)
assert.deepEqual(file.subarray(4725),raw)
assert.throws(()=>new TinyVision(file.subarray(0,-1)))
const padded=Buffer.concat([Buffer.of(1,2,3),file,Buffer.of(4)])
const model=new TinyVision(padded.subarray(3,-1)),bytes=model.peerWeights
assert.deepEqual(Buffer.from(bytes),raw)
assert.deepEqual([...bytes.subarray(92)],[75,40,3,30,35,50,90,50,6,4])
const scale=raw.readFloatLE(84),bias=raw.readFloatLE(88)
assert.equal(scale,0.027954818680882454)
assert.equal(bias,-0.34582939743995667)
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-10,a+' != '+b)

// At 75 pixels the raw margin stops applying and at least three base boxes
// are required. Check the two logit offsets and the half-strength boost.
const box={x:40,y:50,w:28,h:60,score:-.4,label:'person'}
const tall={...box,h:75},zero=new Float64Array(84)
assert.equal(peerScore22(bytes,zero,tall,2),-Infinity)
close(peerScore22(bytes,zero,tall,3),bias-Math.log(35/65))
close(peerScore22(bytes,zero,{...box,h:74},1),.5*(bias-Math.log(30/70)))
const signed=zero.slice()
signed[0]=.5;signed[52]=1;signed[83]=-1
close(peerScore22(bytes,signed,tall,3),(3*.5-127+74)*scale+bias-Math.log(35/65))
close(peerScore22(bytes,signed,{...box,score:-.5},1),-.1)

// Flat synthetic input, identical proposal in A and one-third overlap in B.
const w=200,h=160,p=new Uint8Array(w*h*4)
const detail=[box,{...box,score:-1}]
const grid=[[{b:box,x:[]}],[{b:{...box,x:54,score:1},x:[]}],[],[]]
const v=peerVector22(model,p,w,h,box,[],grid,detail,bytes)
assert.equal(v.length,84)
assert.ok(v.every(Number.isFinite))
close(v[0],-.4)
close(v[1],Math.log(.8))
close(v[8],.6)
close(v[9],-.24)
close(v[10],Math.log(3))
close(v[11],-.4)
close(v[12],1/(1+Math.exp(.4))+1/(1+Math.E))
close(v[49],1)
close(v[50],1/3)
close(v[51],-.4)
close(v[53],1/3)
close(v[59],.4+1/3)
close(v[60],1)
close(v[76],2/3)
close(peerScore22(bytes,v,box,0),0)

// Force a low classifier score to isolate the small-box fallback, clipping,
// duplicate suppression and the difference between weak and accepted boxes.
const stub=Buffer.from(bytes)
stub.fill(0,0,84)
stub.writeFloatLE(-20,88)
const run=(raw,base=[],merged=[])=>peers22(model,p,w,h,base,grid,raw,merged,stub)
assert.deepEqual(run(detail),[{...box,score:.7}])
assert.deepEqual(run([{...box,score:-.401},tall,{...box,h:23},{...box,w:4}]),[])
assert.deepEqual(run([box],[{...box,score:1}]),[])
assert.deepEqual(run([box],[],[{...box,score:.7}]),[])
assert.equal(run([box],[],[{...box,score:.69}]).length,1)
assert.deepEqual(run([box,{...box,score:-.2}]),[{...box,score:.7+.2}])
const left={...box,w:34},right={...left,x:left.x+16,score:.7}
assert.deepEqual(run([left],[],[right]),[]) // IoU = 18/50 exactly.
const clipped=run([{...box,x:-5}])
assert.equal(clipped[0].x,0)
assert.equal(clipped[0].w,23)
stub.writeFloatLE(2,88)
const peer={...tall,x:150,score:1}
assert.deepEqual(run([tall],[peer,peer]),[])
const added=run([tall],[peer,peer,peer])
assert.equal(added.length,1)
close(added[0].score,.7+2-Math.log(35/65))
console.log('Verified v22 peer weights, grid support, score blending, size gates and suppression.')
