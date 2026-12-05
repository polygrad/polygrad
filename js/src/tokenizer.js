'use strict'

/**
 * Tokenizer -- BPE tokenizer for LLM inference.
 *
 * Usage:
 *   const tok = polygrad.Tokenizer.fromGGUF(ggufBytes)
 *   const ids = tok.encode('Hello world')
 *   const text = tok.decode(ids)
 *   tok.free()
 *
 * Vocabulary-ranked GGUF BPE following tinygrad SimpleTokenizer.
 */

function createBoundTokenizerClass(runtime) {
  const _runtime = runtime

  class Tokenizer {
    constructor(handle) {
      if (!handle) throw new Error('polygrad: null tokenizer handle')
      this._handle = handle
      this._rt = _runtime
    }

    static fromGGUF(ggufBytes) {
      const api = _runtime._core.model
      if (!(ggufBytes instanceof Uint8Array))
        ggufBytes = new Uint8Array(ggufBytes)
      const handle = api.tokenizerFromGGUF(ggufBytes)
      if (!handle) throw new Error('polygrad: tokenizer fromGGUF failed')
      return new Tokenizer(handle)
    }

    static fromJSON(jsonBytes, { strict = true, onWarning } = {}) {
      if (onWarning !== undefined && typeof onWarning !== 'function') throw new TypeError('onWarning must be a function')
      if (typeof strict !== 'boolean') throw new TypeError('polygrad: tokenizer strict must be a boolean')
      const core = _runtime._core
      if (!core || _runtime._closing) throw new Error('polygrad runtime is disposed or closing')
      const api = core.model
      if (typeof jsonBytes === 'string')
        jsonBytes = new TextEncoder().encode(jsonBytes)
      if (!(jsonBytes instanceof Uint8Array))
        jsonBytes = new Uint8Array(jsonBytes)
      const { handle, diagnostic } = api.tokenizerFromJSON(jsonBytes, strict)
      try {
        if (diagnostic.severity === 1) {
          if (onWarning) onWarning({ ...diagnostic })
          else console.warn('polygrad: ' + diagnostic.message)
        }
        if (_runtime._core !== core || _runtime._closing) throw new Error('polygrad runtime is disposed or closing')
        return new Tokenizer(handle)
      } catch (error) {
        // A caller's warning handler may dispose the runtime. Keep the
        // context-free tokenizer's cleanup owner until publication, and never
        // replace the caller's exception with a secondary cleanup exception.
        try { api.tokenizerFree(handle) } finally { throw error }
      }
    }

    encode(text) {
      const api = this._rt._core.model
      return api.tokenize(this._handle, text)
    }

    decode(ids) {
      const api = this._rt._core.model
      if (ids instanceof Int32Array) return api.detokenize(this._handle, ids)
      return api.detokenize(this._handle, Int32Array.from(ids))
    }

    get vocabSize() {
      return this._rt._core.model.tokenizerVocabSize(this._handle)
    }

    get bosId() {
      return this._rt._core.model.tokenizerBosId(this._handle)
    }

    get eosId() {
      return this._rt._core.model.tokenizerEosId(this._handle)
    }

    free() {
      if (this._handle) {
        this._rt._core.model.tokenizerFree(this._handle)
        this._handle = null
      }
    }
  }

  return Tokenizer
}

module.exports = { createBoundTokenizerClass }
