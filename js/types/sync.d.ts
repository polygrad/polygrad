import type * as API from './api.js'
export type * from './api.js'
export * from './errors.js'

export const TRAINING: API.TrainingFlag
export const Context: API.Runtime['Context']
export const ContextAsync: API.Runtime['ContextAsync']
export type Tensor = API.Tensor
export const Tensor: API.TensorConstructor
export type Tokenizer = API.Tokenizer
export const Tokenizer: API.Runtime['Tokenizer']
export const nn: API.NN
export const linalg: API.Linalg
export const optim: API.NN['optim']
export const uop: API.Runtime['uop']
export const jit: API.Runtime['jit']
export const jitAsync: API.Runtime['jitAsync']
declare const capture: API.Runtime['function']
export { capture as function }
export const compile: API.Runtime['compile']
export const compileAsync: API.Runtime['compileAsync']
export const stats: API.Runtime['stats']
export const canRun: API.Runtime['canRun']
export function disposeDefault(): void
