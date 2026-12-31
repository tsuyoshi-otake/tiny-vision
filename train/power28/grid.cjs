// The calibration cache records all three training runs in a single scan.
'use strict'
const fs=require('node:fs')
const {batch}=require('../wide26/batch.cjs')
const {digest}=require('../wide26/trace.cjs')
const {tap}=require('../tail27/tap.cjs')
const {extract}=require('../tail27/grid.cjs')
const {decode}=require('./power.cjs')
const {project}=require('./project.cjs')
function make(...files){
 const engine=tap(),blobs=files.map(f=>fs.readFileSync(f))
 const heads=blobs.map(decode),hashes=blobs.map(digest)
 return (row,p)=>JSON.stringify({id:row.id,hashes,
    ...extract(engine,p,row.width,row.height,heads,null,project)})
}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
