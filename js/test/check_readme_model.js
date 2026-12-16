'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

async function runExample(browser, port, device, packageDir, guide, mode) {
  const readme = fs.readFileSync(path.resolve(__dirname, '../..', guide), 'utf8')
  const marker = '<!-- readme-test: ' + mode + ' -->'
  const parts = readme.split(marker)
  assert.equal(parts.length, 2, `expected one ${mode} in ${guide}`)
  const match = parts[1].match(/^\s*```js\n([\s\S]*?)```/)
  assert(match, `missing JavaScript example after ${marker}`)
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
    return result.output
  } finally { await page.close() }
}

async function checkReadmeModel(browser, port, device, packageDir) {
  for (const guide of ['README.md', 'js/README.md']) {
    const output = await runExample(browser, port, device, packageDir, guide, 'browser-model')
    assert.equal(output.length, 1, 'example must print its prediction')
    const values = output[0][0], expected = [11, 14, 17, 20, 23]
    assert(Array.isArray(values) && values.length === expected.length)
    values.forEach((value, i) => assert(Number.isFinite(value) && Math.abs(value - expected[i]) < 0.1,
      `README prediction[${i}]: expected ${expected[i]}, got ${value}`))
    console.log(`[README/${device}] ${guide} ${JSON.stringify(values)}`)
  }
  const replay = await runExample(browser, port, device, packageDir, 'js/README.md', 'browser-jit')
  assert.deepEqual(replay, [
    [[2, 4, 6], false, 0],
    [[4, 8, 12], true, 0],
    [[6, 12, 18], true, 1],
  ])
  return {passed:3, failed:0}
}

module.exports = { checkReadmeModel }
