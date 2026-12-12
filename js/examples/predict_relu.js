'use strict'

// Run after py/examples/train_relu.py. Only relu.pgb is needed for inference.
const fs = require('node:fs')
const path = require('node:path')
const { create } = require('polygrad')

const directory = process.argv[2] || '.'
const reference = JSON.parse(fs.readFileSync(path.join(directory, 'relu.json'), 'utf8'))
const runtime = create({ core: process.env.POLY_CORE || 'auto' })
try {
  const model = runtime.Model.load(path.join(directory, 'relu.pgb'))
  try {
    const { prediction } = model.forward({ x: Float32Array.from(reference.x) })
    if (prediction.length !== reference.prediction.length) throw new Error('Prediction count changed')
    const error = Math.max(...prediction.map((value, i) => Math.abs(value - reference.prediction[i])))
    if (!(error <= 1e-5)) throw new Error(`Python/JS prediction error ${error}`)
    console.log(JSON.stringify({ core: runtime.core, prediction: Array.from(prediction), error }))
  } finally {
    model.dispose()
  }
} finally {
  runtime.dispose()
}
