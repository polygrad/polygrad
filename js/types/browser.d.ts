import type * as API from './api.js'
export * from './sync.js'
export type Runtime = API.Runtime<never>
export type Model = API.Model<never>
export const Model: API.ModelConstructor<never>
export const models: Runtime['models']
export function create(opts?: API.BrowserOptions & { device?: 'auto' | 'cpu' | 'interp' }): Runtime
/** The sync bundle rejects asynchronous startup. Use polygrad/browser/async. */
export function createAsync(): Promise<never>
export function getDefaultRuntime(): Runtime
