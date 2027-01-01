// Compile the SIMD kernels to kernels.wasm. Needs rustc with the
// wasm32-unknown-unknown target. RUSTC selects another compiler. The folder
// name is replaced, so the published file holds no path of the build machine.
'use strict'
const {execFileSync}=require('node:child_process'),path=require('node:path')
execFileSync(process.env.RUSTC||'rustc',['--edition','2021','--target','wasm32-unknown-unknown','--crate-type','cdylib','--crate-name','kernels',
 ...['link-arg=--export=__heap_base','opt-level=3','lto=fat','codegen-units=1','panic=abort','strip=symbols','target-feature=+simd128'].flatMap(x=>['-C',x]),
 `--remap-path-prefix=${__dirname}=kernels`,
 '-o',path.join(__dirname,'kernels.wasm'),path.join(__dirname,'lib.rs')],{stdio:'inherit'})
