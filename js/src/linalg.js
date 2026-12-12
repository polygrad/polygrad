'use strict'

// Keep the function signatures, defaults and returned Tensor owners identical
// to the corresponding methods. A bound namespace also checks the first input.
const methods = [
  'svd', 'svdvals', 'qr', 'eigh', 'eigvalsh', 'lu', 'cholesky', 'choleskySolve',
  'solve', 'solveTriangular', 'triangularSolve', 'lstsq', 'inv', 'pinv', 'det',
  'slogdet', 'matrixRank', 'cond', 'norm', 'vectorNorm', 'matrixNorm', 'newtonSchulz',
  'cholesky_solve', 'solve_triangular', 'triangular_solve', 'matrix_rank',
  'vector_norm', 'matrix_norm', 'newton_schulz'
]

function createLinalg(runtime) {
  return Object.fromEntries(methods.map(name => [name, (x, ...args) => {
    if (runtime && !runtime._core) throw new Error('polygrad runtime has been disposed')
    if (!x?._rt?.Tensor || !(x instanceof x._rt.Tensor)) throw new TypeError('expected a Polygrad Tensor')
    if (runtime && x._rt !== runtime) throw new TypeError('linalg input belongs to another Runtime')
    x._requireLive()
    return x[name](...args)
  }]))
}

module.exports = { createLinalg }
