'use strict'

const fs = require('fs')
const path = require('path')
const { spawnSync } = require('child_process')

const scriptsDir = __dirname
const pkgDir = path.resolve(scriptsDir, '..')
const repoDir = path.resolve(pkgDir, '..')

function run(cmd, args, extraEnv) {
  const result = spawnSync(cmd, args, {
    cwd: pkgDir,
    stdio: 'inherit',
    env: { ...process.env, ...extraEnv }
  })
  if (result.status !== 0) {
    process.exit(result.status || 1)
  }
}

// Generation is a publisher dependency, never an install-time requirement.
run('make', ['-C', repoDir, 'extension-bindings'])
run('make', ['-C', repoDir, 'extension-sdk'])
run(process.execPath, [path.join(scriptsDir, 'sync-csrc.js')])

// A developer pack must never pick up an earlier release's addon.
const prebuild = path.join(pkgDir, 'prebuilds/linux-x64/polygrad_napi.node')
fs.rmSync(prebuild, { force: true })
if (process.env.POLYGRAD_PREBUILD_DIR) {
  run('bash', [path.join(repoDir, 'scripts/build_js_prebuild.sh'), '--stage', prebuild])
}

// npm tarballs publish explicit sync/async WASM and browser dist artifacts.
// Build them here so `npm pack` from a clean checkout produces a complete tarball.
const makeEnv = {
  EM_CACHE: process.env.EM_CACHE || path.join(repoDir, 'build', '.emcache')
}

if (!process.env.EMSDK_PYTHON && fs.existsSync('/usr/bin/python3')) {
  makeEnv.EMSDK_PYTHON = '/usr/bin/python3'
}

run('make', ['-C', repoDir, 'wasm-pkg'], makeEnv)
run('bash', [path.join(scriptsDir, 'build-browser.sh')])

const required = [
  ...['node', 'node-async', 'browser', 'browser-async'].flatMap(entry =>
    ['ts', 'mts'].map(ext => path.join(pkgDir, 'types', entry + '.d.' + ext))),
  ...['api', 'errors', 'sync', 'tensor', 'unary'].map(name => path.join(pkgDir, 'types', name + '.d.ts')),
  path.join(pkgDir, 'csrc'),
  path.join(pkgDir, 'wasm', 'core.async.js'),
  path.join(pkgDir, 'wasm', 'core.sync.js'),
  path.join(pkgDir, 'src', 'index.mjs'),
  path.join(pkgDir, 'src', 'index.async.mjs'),
  path.join(pkgDir, 'dist', 'polygrad.sync.js'),
  path.join(pkgDir, 'dist', 'polygrad.sync.mjs'),
  path.join(pkgDir, 'dist', 'polygrad.async.js'),
  path.join(pkgDir, 'dist', 'polygrad.async.mjs')
]

for (const target of required) {
  if (!fs.existsSync(target)) {
    console.error(`prepack: missing required publish artifact: ${target}`)
    process.exit(1)
  }
}
