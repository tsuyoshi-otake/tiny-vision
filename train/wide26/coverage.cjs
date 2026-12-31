// Usage: node train/wide26/coverage.cjs data/dev.json data/dev-proposals data/dev-views
// Diagnostic only. Each GT independently asks whether any cached box overlaps.
// A single proposal may cover multiple GTs. No matching, voting or F1 scoring.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const wideLimit=.37*Math.exp(1.35/2.25) // same as eval.cjs
const valid=b=>[b.x,b.y,b.w,b.h,b.score??0].every(Number.isFinite)&&b.w>0&&b.h>0
function overlaps(a,b){
 const z=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*
         Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
 return z/(a.w*a.h+b.w*b.h-z)>=.5
}

function pools(grid,alt){
 const base=grid.original,views=alt.views.flat(),[head74,head37]=grid.wide
 const legacy=grid.legacy,baseline=base.filter(b=>b.score>=.7)
 const sets={baseline,base,legacy,head74,head37,views}
 // A union of evidence sources, before the learned ranker and suppression.
 const common=[base,legacy]
 const union={baseLegacy:common,baseLegacy74:[...common,head74],baseLegacy37:[...common,head37],
  baseLegacyViews:[...common,views],baseLegacyViews74:[...common,views,head74],
  baseLegacyViews37:[...common,views,head37],all:[...common,views,head74,head37]}
 for(const [i,v] of alt.views.entries()){
  sets['view'+i]=v
  union['baseLegacyView'+i]=[...common,v]
 }
 for(const boxes of Object.values(sets))assert(boxes.every(b=>valid(b)&&Number.isFinite(b.score)))
 return {sets,union}
}

function coverage(rows,proposalDir,viewDir){
 assert(rows.length>0&&rows.every(r=>Number.isSafeInteger(r.id)&&Array.isArray(r.gt)))
 assert.equal(new Set(rows.map(r=>r.id)).size,rows.length,'Duplicate image IDs')
 let config,groups
 for(const row of rows){
  const read=dir=>JSON.parse(fs.readFileSync(path.join(dir,row.id+'.bin'),'utf8'))
  const grid=read(proposalDir),alt=read(viewDir)
  assert.equal(grid.id,row.id);assert.equal(alt.id,row.id)
  assert.deepEqual(grid.settings.ratio,[.74,.37])
  assert.equal(grid.wide.length,2);assert.equal(grid.hashes.length,2)
  assert.equal(alt.views.length,4);assert.equal(alt.table.length,20)
  const current={settings:grid.settings,headHashes:grid.hashes,viewTable:alt.table}
  const {sets,union}=pools(grid,alt)
  if(!config){
   config=current
   const fields=['people',...Object.keys(sets),...Object.keys(union)]
   const blank=()=>Object.fromEntries(fields.map(k=>[k,0]))
   groups={all:blank(),smallWide:blank(),smallOther:blank(),largeWide:blank(),largeOther:blank()}
  }else assert.deepEqual(current,config,'Inconsistent head or view cache at '+row.id)
  for(const g of row.gt){
   assert(valid(g)&&g.h>=32,'Invalid ground truth at '+row.id)
   const group=(g.h<75?'small':'large')+(g.w/g.h>wideLimit?'Wide':'Other')
   const hit=new Set(Object.values(sets).filter(boxes=>boxes.some(b=>overlaps(b,g))))
   for(const counts of [groups.all,groups[group]]){
    counts.people++
    for(const [key,boxes] of Object.entries(sets))if(hit.has(boxes))counts[key]++
    for(const [key,lists] of Object.entries(union))if(lists.some(boxes=>hit.has(boxes)))counts[key]++
   }
  }
 }
 return {images:rows.length,iou:.5,wideLimit,smallHeight:[32,75],...config,
  method:'Independent GT coverage before voting or one-to-one matching. Height range [32,75) px.',
  sources:'baseline = original score >= 0.70. base = all cached original boxes. legacy = cached B peaks. views = union of view0..3. Combined names are unions. all includes both experimental heads.',
  groups}
}
module.exports={coverage,overlaps}
if(require.main===module){
 const [manifest,proposalDir,viewDir]=process.argv.slice(2)
 assert(manifest&&proposalDir&&viewDir,'Expected dev.json, proposal directory and view directory')
 const rows=JSON.parse(fs.readFileSync(manifest,'utf8'))
 console.log(JSON.stringify(coverage(rows,proposalDir,viewDir),null,2))
}
