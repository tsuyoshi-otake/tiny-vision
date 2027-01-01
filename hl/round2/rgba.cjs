// Recreate the benchmark input on demand, including the same colour conversion.
const sharp = require('sharp')
const path = require('node:path')
const { createInterface } = require('node:readline')
const { once } = require('node:events')
sharp.cache(false)
sharp.concurrency(1)
async function main() {
  for await (const id of createInterface({input: process.stdin})) {
    if (!/^\d{12}$/.test(id)) throw Error('Invalid photo ID')
    const data = await sharp(path.join(process.argv[2], id + '.jpg'))
      .toColourspace('srgb').ensureAlpha().raw().toBuffer()
    if (!process.stdout.write(data)) await once(process.stdout, 'drain')
  }
}
main().catch(e => { console.error(e); process.exitCode = 1 })
