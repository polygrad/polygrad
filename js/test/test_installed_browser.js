'use strict'

// Resolve the installed package from the consumer directory, independent of the checkout.
const assert = require('node:assert/strict')
const { createHash } = require('node:crypto')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const esbuild = require('esbuild')

const pkg = path.resolve(__dirname, '..')
const control = fs.mkdtempSync(path.join(os.tmpdir(), 'polygrad-web-'))

function bundle(dir, source, esm, file) {
  const result = esbuild.buildSync({
    absWorkingDir: dir,
    stdin: { contents: source, resolveDir: dir },
    bundle: true, platform: 'browser', format: esm ? 'esm' : 'iife',
    write: false, metafile: true
  })
  const inputs = Object.keys(result.metafile.inputs).filter(name => name !== '<stdin>')
  assert.deepEqual(inputs, ['node_modules/polygrad/dist/' + file], 'unexpected browser bundle inputs')
  return Buffer.from(result.outputFiles[0].contents)
}

try {
  // Resolve the same imports with only the browser distribution available.
  // This follows legitimate browser changes without pinning a release's bytes.
  const web = path.join(control, 'node_modules', 'polygrad')
  fs.cpSync(path.join(pkg, 'dist'), path.join(web, 'dist'), { recursive: true })
  fs.copyFileSync(path.join(pkg, 'package.json'), path.join(web, 'package.json'))
  for (const spec of ['polygrad', 'polygrad/browser', 'polygrad/async', 'polygrad/browser/async']) {
    const isAsync = spec.endsWith('/async')
    const factory = isAsync ? 'createAsync' : 'create'
    for (const mode of ['import', 'require']) {
      const esm = mode === 'import'
      const file = `polygrad.${isAsync ? 'async' : 'sync'}.${esm ? 'mjs' : 'js'}`
      const source = esm
        ? `import { ${factory} } from '${spec}'; export const run = () => ${factory}({core:'wasm'});`
        : `const { ${factory} } = require('${spec}'); globalThis.__pg = () => ${factory}({core:'wasm'});`
      const expected = bundle(control, source, esm, file)
      const actual = bundle(process.cwd(), source, esm, file)
      assert(actual.equals(expected), `${mode} ${spec} differs from browser-only bundle`)
      const text = actual.toString()
      assert(text.includes(isAsync ? 'core.async.js' : 'core.sync.js') &&
             !text.includes(isAsync ? 'core.sync.js' : 'core.async.js'), `${mode} ${spec} bundled wrong browser core`)
      console.log('OK', mode, spec, actual.length, createHash('sha256').update(actual).digest('hex'))
    }
  }
} finally {
  fs.rmSync(control, { recursive: true, force: true })
}
