'use strict'

const pg = require('..')
const {runLifecycleTests} = require('./test_lifecycle')

;(async () => {
  let failed = 0
  for (const core of ['native', 'wasm']) {
    const result = await runLifecycleTests(opts => pg.create({core, device:'cpu', ...opts}),
      {filter:process.env.POLY_TEST_FILTER || ''})
    console.log(JSON.stringify({core, ...result}))
    failed += result.failed
  }
  if (failed) process.exitCode = 1
})().catch(error => { console.error(error); process.exitCode = 1 })
