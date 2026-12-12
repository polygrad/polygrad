export class PolyAsyncRequired extends Error {
  constructor(method: string, asyncMethod: string)
  readonly method: string
  readonly asyncMethod: string
}
export class PolyWasmSyncUnsupported extends Error {
  constructor(message?: string)
}
