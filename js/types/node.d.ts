import type * as API from './api.js'
export * from './sync.js'
export function create(opts?: API.RuntimeOptions): API.Runtime
export function createAsync(opts?: API.RuntimeOptions): Promise<API.Runtime>
export function getDefaultRuntime(): API.Runtime
export type Model = API.Model
export const Model: API.ModelConstructor
export const models: API.Runtime['models']
export const ROLE_PARAM: number
export const ROLE_INPUT: number
export const ROLE_TARGET: number
export const ROLE_OUTPUT: number
export const ROLE_AUX: number
export const OPTIM_NONE: number
export const OPTIM_SGD: number
export const OPTIM_ADAM: number
export const OPTIM_ADAMW: number
