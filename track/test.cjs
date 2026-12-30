const {readFileSync}=require('node:fs')
const assert=require('node:assert/strict')
const test=require('node:test')
const Tracker=Function(readFileSync(__dirname+'/track.js','utf8')+'\nreturn Tracker')()
const box=(x,y=15,label='person')=>({x,y,w:24,h:60,label,score:.86})
const ids=dets=>dets.map(d=>d.id)

test('shuffled input preserves labels, metadata and one-to-one IDs',()=>{
  const t=new Tracker()
  const mask=new Uint8Array([2,0,1])
  const dets=[box(8),box(10,15,'bus'),{...box(80),mask}]
  const out=t.update(dets,0)
  assert.deepEqual(ids(out),[1,2,3])
  assert.equal(out[2].mask,mask)
  assert.equal(out[2].score,dets[2].score)
  assert.ok(!('id' in dets[0]))
  const next=t.update([box(82),box(8,15,'bus'),box(10),box(10)],.1)
  assert.deepEqual(ids(next),[3,2,1,4])
  assert.deepEqual(out[2].trail,[[92,45]])
  assert.deepEqual(next[0].trail,[[92,45],[94,45]])
})

test('global assignment under competition for a nearby box',()=>{
  const t=new Tracker()
  t.update([box(20),box(35)],0)
  // The first detection is closer to 20 but the second cannot reach 35.
  assert.deepEqual(ids(t.update([box(26),box(10)],.1)),[2,1])
})

for(const hide of [false,true]){
  test('two crossing paths'+(hide?' with five missing detections':' with both visible'),()=>{
    const t=new Tracker()
    for(let i=0;i<24;i++){
      const a=box(i*6),b=box(114-i*6)
      const rows=hide&&i>=7&&i<=11?[[b,2]]:[[a,1],[b,2]]
      if(i%2)rows.reverse()
      const out=t.update(rows.map(r=>r[0]),i/10)
      assert.deepEqual(ids(out),rows.map(r=>r[1]))
    }
  })
}

test('no fabricated boxes, short gaps keep IDs, long gaps expire them',()=>{
  const t=new Tracker()
  t.update([box(0)],0)
  t.update([box(8)],.2)
  assert.deepEqual(t.update([],.7),[])
  assert.deepEqual(ids(t.update([box(40)],1)),[1])
  assert.deepEqual(ids(t.update([box(41)],2.1)),[2])
  assert.deepEqual(ids(t.update([box(400)],2.2)),[3])
})

test('bounded history, repeated frame, time reversal and explicit reset',()=>{
  const t=new Tracker()
  for(let i=0;i<50;i++)t.update([box(i)],i/30)
  const out=t.update([box(49)],49/30)
  assert.equal(out[0].trail.length,20)
  assert.deepEqual(out[0].trail[0],[42,45])
  assert.deepEqual(t.update([box(0)],0)[0].trail,[[12,45]])
  assert.deepEqual(ids(t.update([box(222)],1)),[2])
  t.reset()
  assert.deepEqual(ids(t.update([box(222)],2)),[1])
})

test('12 tracks, 160 frames, shuffled order, irregular drops and subpixel jitter',()=>{
  const t=new Tracker()
  let count=0
  for(let i=0;i<160;i++){
    const items=[]
    for(let k=0;k<12;k++){
      if(i>2&&(i+7*k)%23<3)continue
      const dir=k%2?-1:1
      const x=250+dir*(3*i-239)+Math.sin(i+k)*.3
      const y=90*Math.floor(k/2)+Math.cos(i+k)*.5
      items.push([box(x,y),k+1])
    }
    if(i)items.sort((a,b)=>a[0].x-b[0].x)
    const out=t.update(items.map(item=>item[0]),i/25)
    assert.deepEqual(ids(out),items.map(item=>item[1]))
    count+=out.length
  }
  console.log('Synthetic multi-track detections checked',count)
})
