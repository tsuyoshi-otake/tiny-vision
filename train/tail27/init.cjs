// Start from the four strongest B5 channels for the old person score.
'use strict'
const {Model,original}=require('../wide26/trace.cjs')
const net=new Model(original).grids[1]
const {weights,bias}=net.conv[4]
const keep=Array.from({length:8},(_,i)=>i).sort((a,b)=>Math.abs(net.head[b])-Math.abs(net.head[a])).slice(0,4)
const w=Array.from({length:48},(_,i)=>keep.map(j=>weights[i*16+j]))
const head=Array.from({length:8},(_,i)=>Array.from({length:5},(_,j)=>net.head[16*j+i]))
console.log(JSON.stringify({keep,w,b:keep.map(j=>bias[j]),head,bias:Array.from(net.bias)}))
