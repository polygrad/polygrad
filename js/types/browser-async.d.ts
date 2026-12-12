import type * as API from './api.js'
export type * from './api.js'
export * from './errors.js'
export type Runtime = API.Runtime<never>
export type Model = API.Model<never>
export function createAsync(opts?: API.BrowserOptions): Promise<Runtime>
/** The async browser bundle requires explicit asynchronous startup. */
export function create(): never
export function getDefaultRuntime(): never
export function disposeDefault(): void
