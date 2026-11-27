'use strict'

const http = require('http')
const fs = require('fs')
const path = require('path')

const MIME = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.wasm': 'application/wasm',
}

const jsDir = path.resolve(__dirname, '..', '..')
const packageArg = process.argv.indexOf('--package-dir')
const packageDir = packageArg < 0 ? jsDir : path.resolve(process.argv[packageArg + 1])

const server = http.createServer((req, res) => {
  const url = (req.url || '/').split('?')[0]
  if (url === '/preflight' || url === '/readme/') {
    res.writeHead(200, { 'Content-Type': 'text/html' })
    res.end('<!doctype html><title>Browser preflight</title>')
    return
  }
  if (url === '/readme/linear.pgb') {
    fs.readFile(path.join(jsDir, '../build/readme/linear.pgb'), (error, data) => {
      res.writeHead(error ? 404 : 200, {'Content-Type':'application/octet-stream'})
      res.end(error ? 'run make build/readme/linear.pgb' : data)
    })
    return
  }
  const encoderFiles = ['/onnx-encoder/onnx/model.onnx', '/onnx-encoder/model.pgb', '/onnx-encoder/oracle.json']
  if (process.env.POLY_ONNX_ENCODER_DIR && encoderFiles.includes(url)) {
    const file = path.join(process.env.POLY_ONNX_ENCODER_DIR, url.slice('/onnx-encoder/'.length))
    const stream = fs.createReadStream(file)
    stream.on('error', () => {
      if (!res.headersSent) res.writeHead(404)
      res.end('encoder artifact missing')
    })
    stream.pipe(res)
    return
  }
  if (url === '/favicon.ico') {
    res.writeHead(204)
    res.end()
    return
  }
  const extension = ['/extension/author.wasm', '/extension-methods/author.wasm'].includes(url)
  // Only runtime assets come from the installed tarball. Test code stays local.
  const root = url.startsWith('/dist/') ? packageDir : jsDir
  const filePath = extension ? path.join(jsDir, '../build', url.slice(1)) :
    path.join(root, url === '/' ? '/test/browser/index.html' : url)

  if (!extension && !filePath.startsWith(root + path.sep)) {
    res.writeHead(403)
    res.end('forbidden')
    return
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404)
      res.end('not found: ' + url)
      return
    }
    const ext = path.extname(filePath)
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' })
    res.end(data)
  })
})

// WebGPU requires: secure context (localhost), real GPU, --enable-unsafe-webgpu.
// Headed mode under the existing real display or Xvfb is needed because
// Playwright's headless-shell binary doesn't expose navigator.gpu.
const WEBGPU_ARGS = [
  '--no-sandbox',
  '--enable-unsafe-webgpu',
  '--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE',
  '--disable-gpu-sandbox',
  '--ignore-gpu-blocklist',
  '--disable-software-rasterizer',
  '--use-angle=vulkan',
]

function executableExists(file) {
  try { fs.accessSync(file, fs.constants.X_OK); return true }
  catch (e) { return false }
}

function parseBrowserSpec(raw) {
  let label = raw
  let body = raw
  const eq = raw.indexOf('=')
  if (eq >= 0) {
    label = raw.slice(0, eq)
    body = raw.slice(eq + 1)
  }

  let name = body
  let target = ''
  const at = body.indexOf('@')
  if (at >= 0) {
    name = body.slice(0, at)
    target = body.slice(at + 1)
  }

  let launcherName = name
  let channel = ''
  let executablePath = ''
  if (name === 'chrome' || name === 'chrome-stable') {
    launcherName = 'chromium'
    channel = 'chrome'
  } else if (name.startsWith('chrome-')) {
    launcherName = 'chromium'
    channel = name.slice('chrome-'.length)
  }

  if (target) {
    if (target.startsWith('/')) executablePath = target
    else channel = target
  }

  if (!['chromium', 'firefox', 'webkit'].includes(launcherName)) {
    throw new Error(`unknown browser spec '${raw}'`)
  }
  return { raw, label, launcherName, channel, executablePath }
}

function parseBrowserSpecs() {
  return (process.env.POLY_BROWSER_BROWSERS || process.env.POLY_BROWSER_ENGINES || 'chromium')
    .split(',')
    .map(s => s.trim())
    .filter(Boolean)
    .map(parseBrowserSpec)
}

function parseDevices(value = process.env.POLY_BROWSER_DEVICES) {
  return (value || 'auto,interp,webgpu').split(',').map(s => s.trim()).filter(Boolean)
}

function launchOptionsFor(spec, device) {
  const opts = {}
  if (spec.channel) opts.channel = spec.channel
  if (spec.executablePath) opts.executablePath = spec.executablePath
  // Use the same available full browser for every Chromium lane. A private
  // XDG cache need not contain Playwright's separate headless-shell download.
  if (spec.launcherName === 'chromium' && !opts.executablePath && !opts.channel &&
      executableExists('/usr/bin/google-chrome')) {
    opts.executablePath = '/usr/bin/google-chrome'
  }

  if (device === 'webgpu') {
    if (spec.launcherName !== 'chromium') {
      return { skip: `WebGPU tests currently require a Chromium-family browser` }
    }
    // WebGPU needs the full Chrome binary (not headless-shell) with GPU access.
    opts.headless = false
    opts.ignoreDefaultArgs = ['--enable-unsafe-swiftshader']
    opts.args = WEBGPU_ARGS
  }
  return { opts }
}

async function launchForDevice(playwright, spec, device) {
  if (spec.executablePath && !executableExists(spec.executablePath)) {
    return { skip: `executable not found: ${spec.executablePath}` }
  }
  const { skip, opts } = launchOptionsFor(spec, device)
  if (skip) return { skip }
  const launcher = playwright[spec.launcherName]
  const browser = await launcher.launch(opts)
  return { browser }
}

async function runForDevice(browser, port, device, spec) {
  const debugLevel = process.env.POLY_DEBUG || process.env.DEBUG || ''
  const testFilter = process.env.POLY_TEST_FILTER || ''
  const url = `http://127.0.0.1:${port}/?device=${device}` +
    (process.argv.includes('--lifecycle') ? '&lifecycle=1' : '') +
    (process.env.POLY_ONNX_ENCODER_DIR ? '&encoder=1' : '') +
    (debugLevel ? `&debug=${encodeURIComponent(debugLevel)}` : '') +
    (testFilter ? `&filter=${encodeURIComponent(testFilter)}` : '')
  const page = await browser.newPage()

  page.on('console', msg => {
    if (msg.type() === 'error') console.error(msg.text())
    else if (msg.type() === 'log' || msg.type() === 'debug' || msg.type() === 'warning')
      console.log(msg.text())
  })
  page.on('pageerror', err => console.error('PAGE ERROR:', err.stack || err.message))

  console.log(`=== browser: ${spec.label}, engine: ${spec.launcherName}, device: ${device} ===`)
  console.log(`[${spec.label}] version: ${browser.version()}`)

  // Test microtasks can defer load; wait for completion through __testResults.
  await page.goto(url, { waitUntil: 'commit' })

  // Full Wasm/INTERP suites include synchronous compilation and training and
  // can exceed a minute before the page yields to Playwright's result poll.
  const timeout = 300000
  const results = await page.waitForFunction(
    () => window.__testResults,
    null,
    { timeout }
  ).then(h => h.jsonValue())

  // Keep the probe out of the test hot path. With lazy WebGPU initialization,
  // concurrently requesting an adapter while Asyncify-backed readback is
  // starting can invalidate Chrome's external WebGPU object handles.
  if (device === 'webgpu') {
    const probe = await page.evaluate(async () => {
      if (!navigator.gpu) return { ok: false, reason: 'navigator.gpu missing' }
      const adapter = await navigator.gpu.requestAdapter()
      if (!adapter) return { ok: false, reason: 'requestAdapter returned null' }
      return { ok: true, features: [...adapter.features] }
    })
    if (probe.ok) {
      console.log(`[webgpu] adapter OK, features: ${probe.features.join(', ')}`)
    } else {
      console.error(`[webgpu] probe: ${probe.reason}`)
    }
  }

  await page.close()
  return results
}

async function probeDevice(browser, port, device) {
  const page = await browser.newPage()
  try {
    await page.goto(`http://127.0.0.1:${port}/preflight`)
    const error = await page.evaluate(async device => {
      if (!WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]))) return 'Wasm unavailable'
      if (device === 'webgpu') {
        if (!navigator.gpu) return 'navigator.gpu missing'
        const adapter = await navigator.gpu.requestAdapter()
        if (!adapter) return 'requestAdapter returned null'
        const gpu = await adapter.requestDevice()
        gpu.destroy()
      }
      return null
    }, device)
    if (error) throw new Error(error)
    return { passed: 1, failed: 0 }
  } finally { await page.close() }
}

function checkTemporarySpace(directory, stats = fs.statfsSync(directory)) {
  // Chromium places shared transfer files here with --disable-dev-shm-usage.
  // Reserve headroom for the full-checkpoint gate, not just the tiny fixtures.
  const required = 2 * 1024 ** 3
  const available = Number(stats.bavail) * Number(stats.bsize)
  if (available < required) throw new Error(
    `Browser temporary directory ${directory} has ${available} bytes free; need at least ${required}. ` +
    'Set BROWSER_TMPDIR to a short path with enough space.')
}

async function main() {
  const preflight = process.argv.includes('--preflight')
  const readme = process.argv.includes('--readme')
  if (preflight) checkTemporarySpace(require('os').tmpdir())
  // Build browser test bundle from test_tensor.js + test_model_runtime.js
  const { execSync } = require('child_process')
  if (!preflight && !readme) execSync('npx esbuild test/browser/test_browser_entry.js --bundle --format=iife --platform=browser --outfile=test/browser/tests.js', {
    cwd: path.resolve(__dirname, '..', '..'),
    stdio: 'inherit'
  })

  const playwright = require('playwright')

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  const port = server.address().port
  console.log(`Server listening on http://127.0.0.1:${port}/`)

  const devices = parseDevices()
  const browserSpecs = parseBrowserSpecs()
  const skipUnavailable = process.env.POLY_BROWSER_SKIP_UNAVAILABLE === '1'
  let totalFailed = 0

  for (const spec of browserSpecs) {
    for (const device of devices) {
      let launched
      try {
        launched = await launchForDevice(playwright, spec, device)
      } catch (e) {
        if (skipUnavailable && !preflight) {
          console.log(`\n[${spec.label}/${device}] skipped: ${e.message}`)
          continue
        }
        throw e
      }
      if (launched.skip) {
        if (preflight) throw new Error(launched.skip)
        console.log(`\n[${spec.label}/${device}] skipped: ${launched.skip}`)
        continue
      }

      const browser = launched.browser
      let r
      try {
        r = preflight ? await probeDevice(browser, port, device) : readme ?
          await require('../check_readme_model').checkReadmeModel(browser, port, device, packageDir) :
          await runForDevice(browser, port, device, spec)
      } finally { await browser.close() }

      if (r.error) {
        console.error(`\n[${spec.label}/${device}] ERROR: ${r.error}`)
        totalFailed++
      } else {
        console.log(
          `\n[${spec.label}/${device}] ${r.passed} passed, ${r.failed} failed` +
          (r.skipped ? `, ${r.skipped} skipped` : '')
        )
        totalFailed += r.failed
      }
    }
  }

  server.close()

  console.log(`\nBrowser total: ${totalFailed === 0 ? 'all passed' : totalFailed + ' failed'}`)
  process.exit(totalFailed > 0 ? 1 : 0)
}

module.exports = { runForDevice, launchOptionsFor, probeDevice, checkTemporarySpace, parseDevices }

if (require.main === module) main().catch(e => {
  console.error(e)
  server.close()
  process.exit(1)
})
