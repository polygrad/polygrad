'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

async function checkReadmeModel(browser, port, device, packageDir) {
  const readme = fs.readFileSync(path.resolve(__dirname, '../../README.md'), 'utf8')
  const match = readme.match(/<!-- readme-test: browser-model -->\s*```js\n([\s\S]*?)```/)
  assert(match, 'root README browser Model example is missing')
  const base = `http://127.0.0.1:${port}`
  const entry = JSON.parse(fs.readFileSync(path.join(packageDir, 'package.json'), 'utf8'))
    .exports['./async'].browser.import.default
  // Resolve the package's browser export as a bundler would. CPU/INTERP exercise
  // the documented device substitution; the WebGPU example runs unchanged.
  assert(match[1].includes("from 'polygrad/async'"))
  assert(match[1].includes("device: 'webgpu'"))
  const code = match[1].replace("from 'polygrad/async'", `from '${new URL(entry, base).href}'`)
    .replace("device: 'webgpu'", `device: '${device === 'auto' ? 'cpu' : device}'`)
  const page = await browser.newPage()
  try {
    await page.goto(`${base}/readme/`)
    await page.evaluate(code => {
      const output = [], log = console.log
      console.log = (...args) => { output.push(args); log(...args) }
      const url = URL.createObjectURL(new Blob([code], {type:'text/javascript'}))
      import(url).then(() => { window.__readmeResults = {output} }, error => {
        window.__readmeResults = {error:String(error.stack || error)}
      }).finally(() => { console.log = log; URL.revokeObjectURL(url) })
    }, code)
    const result = await page.waitForFunction(() => window.__readmeResults, null, {timeout:60000})
      .then(handle => handle.jsonValue())
    assert(!result.error, result.error)
    assert.equal(result.output.length, 1, 'example must print its prediction')
    const values = result.output[0][0], expected = [11, 14, 17, 20, 23]
    assert(Array.isArray(values) && values.length === expected.length)
    values.forEach((value, i) => assert(Number.isFinite(value) && Math.abs(value - expected[i]) < 0.1,
      `README prediction[${i}]: expected ${expected[i]}, got ${value}`))
    console.log(`[README/${device}] ${JSON.stringify(values)}`)
    return {passed:1, failed:0}
  } finally { await page.close() }
}

module.exports = { checkReadmeModel }
