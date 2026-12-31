'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const test=require('node:test')
const {digest}=require('../wide26/trace.cjs')
const {pack,unpack}=require('./codec.cjs')
const {parse,encode,decode,order,select,recover,decide}=require('./detector.cjs')
const {options}=require('./choose.cjs')
const bytes=fs.readFileSync(path.join(__dirname,'vision-direct.bin'))
const dev=require('./results/dev.json'),{body,rank,settings}=unpack(bytes),c=parse(settings)
const box=(x,score=1.7)=>({x,y:10,w:40,h:100,score,label:'person'})
test('every development setting fits five bytes, including its upper fields',()=>{
 for(const mode of [false,true])for(const setting of options(mode)){
  const b=encode(setting)
  assert.equal(b.length,5)
  assert.deepEqual(parse(b),setting)
 }
 for(const invalid of [{mask:0},{blend:110},{floor:0},{peers:4},{margin:-25},{limit:6}])
  assert.throws(()=>encode({...c,...invalid}))
})
test('checkpoint, chosen settings and measurements refer to the same 5000 bytes',()=>{
 assert.equal(bytes.length,5000)
 assert.deepEqual(pack(body,rank,encode(c)),bytes)
 assert.deepEqual(c,dev.choices[0].best.c)
 assert.equal(digest(bytes),dev.sha256)
 for(const k of ['verify','kernels']){
  const r=require('./results/'+k+'.json')
  assert.equal(r.sha256,dev.sha256)
  if(k==='kernels')assert.deepEqual(r.stages.map(l=>l.old_inputs_only.augmented_rank),[20,20,20,20,24])
 }
 assert.equal(dev.candidate.f1,dev.choices[0].best.f1)
})
test('int4 coefficients, block scales and int16 intercept are signed',()=>{
 const r=Buffer.alloc(23,0x78)
 r.set([116,128,140],18)
 r.writeInt16LE(-512,21)
 const params=decode(r)
 assert.equal(params.bias,-2)
 assert.deepEqual(params.coef.filter((_,j)=>j%12<2),[-4,3.5,-8,7,-16,14])
 const x=new Float32Array(36)
 x[25]=.25
 const result=order({base:[],legacy:[],items:[{src:3,b:box(0),x}]},params)
 assert.equal(result.ranked[0].p,1/(1+Math.exp(-1.5)))
})
test('source, confidence, scene size, overlap and duplicate suppression operate independently',()=>{
 const base=[box(0),box(80),box(160)]
 const input={base,legacy:[box(240,-1),box(241,-1)],support:base.map(b=>({b})),
  ranked:[[320,2,.9,0],[400,3,.8,.15],[240,3,.7,0],[480,3,.6,0],[481,3,.5,0],
          [560,3,.4,0],[640,3,.39,0]].map(([x,src,p,overlap])=>({b:box(x),src,p,overlap}))}
 const lite=recover(input,c)
 assert.deepEqual(lite.map(b=>b.x),[0,80,160,240])
 const out=select(input,c,lite)
 assert.deepEqual(out.map(b=>b.x),[0,80,160,240,480,560])
 assert.deepEqual(out.slice(0,4),lite)
 assert.deepEqual(out.slice(-2).map(b=>b.score),[-1.4,-1.6])
 const small={...input,base:base.slice(1),support:input.support.slice(1)}
 assert.deepEqual(select(small,c),small.base)
})
test('a new spatial match can protect a wide box without any legacy support',()=>{
 const b={...box(10,.8),w:65},g={original:[b],legacy:[],a:[],side:[[b]]}
 const r=decide(g,500,300,rank,settings)
 assert.deepEqual(r.boxes,[b])
 assert.deepEqual(r.control,[])
 assert.deepEqual(r.lite,[b])
 const none=decide({...g,side:[[]]},500,300,rank,settings)
 assert.deepEqual(none.control,none.boxes)
})
