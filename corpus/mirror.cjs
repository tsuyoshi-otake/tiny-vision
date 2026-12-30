// Lossless training augmentation. All annotations use half-open coordinates.
'use strict'
const path=require('node:path'), assert=require('node:assert/strict')
const sharp=require('sharp')
const [folder,...names]=process.argv.slice(2)

async function mirror(name){
 const file=path.join(folder,name)
 const original=sharp(file).toColourspace('srgb').removeAlpha()
 const {data,info:{width,height}}=await original.clone().raw().toBuffer({resolveWithObject:true})
 const flipped=path.join(folder,path.parse(name).name+'-flip.png')
 await original.flop().png().toFile(flipped)
 const pixels=await sharp(flipped).raw().toBuffer()
 assert.equal(pixels.length,data.length)
 for(let y=0;y<height;y++){
  for(let x=0;x<width;x++){
   const i=3*(y*width+x),j=3*((y+1)*width-x-1)
   if(data[i]!==pixels[j]||data[i+1]!==pixels[j+1]||data[i+2]!==pixels[j+2])
    throw Error('Horizontal flip mismatch in '+name)
  }
 }
}

async function main(){
 for(const name of names)await mirror(name)
}
main().catch(e=>{console.error(e);process.exitCode=1})
