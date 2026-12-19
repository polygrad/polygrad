import type { DType, Linalg, LogicalPolicy, NumericArray, Shape, Tensor, TensorConstructor, TrainingMode, UOp } from './tensor.js'
export type * from './tensor.js'

export interface RuntimeOptions {
  core?: 'auto' | 'native' | 'wasm'
  device?: string
  env?: Record<string, string>
  kernels?: boolean
  partition?: 'base' | 'cost'
  logical?: LogicalPolicy
  webgpuSubmissionPolicy?: 'batched-reuse' | 'separate-fresh'
}
export interface BrowserOptions extends RuntimeOptions {
  core?: 'auto' | 'wasm'
  device?: 'auto' | 'cpu' | 'interp' | 'webgpu'
}
type Options = Record<string, unknown>
type Bytes = ArrayBuffer | Uint8Array
type OptimizerKind = number | 'sgd' | 'adam' | 'adamw'
type Inputs = Record<string, NumericArray | Tensor | number[]>
type Outputs = Record<string, NumericArray>
type Bindings = Record<string, Tensor>
type ModelValues = Tensor | Bindings
type Controls = Record<string, Tensor | UOp>
type TensorSpec = Options & {inputs?: ModelValues, targets?: ModelValues, controls?: Controls, state?: never} & (
  {outputs: ModelValues, losses?: ModelValues} | {outputs?: ModelValues, losses: ModelValues}
)
// Infer an inline author's own fields before checking references such as this.weight.
type ModelAuthor<I, O, State> = ((inputs: I) => O)
  | (Readonly<State> & {forward(inputs: I): O} & ThisType<State>)
// Capture calls the author synchronously and passes its result directly to the loss.
type CaptureArgs<I, O, T, State, C> = [
  author: ModelAuthor<I & C, O, State>,
  options?: Options & {
    inputs?: I
    targets?: T
    controls?: C
    loss?: keyof C extends never ? (outputs: O, targets: T) => ModelValues : never
    outputs?: never
    losses?: never
    modules?: never
    state?: never
  }
]
type MaybeAsync = void | Promise<void>
export interface FitOptions {
  epochs?: number
  batchSize?: number
  remainder?: 'keep' | 'drop' | 'error'
  entrypoint?: string
  onStep?: (step: number, loss: number) => void
  optimizer?: OptimizerKind
  lr?: number
}

type Parameter = [name: string, shape: Shape, data: NumericArray]
type ParameterGroup = {params: readonly string[], lr?: number, weight_decay?: number}
type DeviceMap = Record<string, string> | Map<string, string>
  | readonly (readonly [string, string] | {module: string, device: string})[]
type ModuleInputs = Tensor | readonly Tensor[] | null
type ModelModule = {name: string, inputs?: ModuleInputs, output: Tensor} | readonly [string, ModuleInputs, Tensor]
type ShapeBounds = [number, number][]
interface ModelBinding {
  name: string
  role: number
  dtype: DType
  shape: Shape
  shapeBounds: ShapeBounds
  trainable: boolean
}
interface Entrypoint {
  name: string
  objective: string | null
  inputs: string[]
  outputs: string[]
}
export interface Model<Path extends string = string> {
  readonly paramCount: number
  readonly bufCount: number
  lastError(): (Error & {code: string, phase: string, diagnostic: Record<string, string | number | bigint>}) | null
  params(): Parameter[]
  paramsAsync(): Promise<Parameter[]>
  paramName(i: number): string
  paramShape(i: number): Shape
  paramDtype(i: number): DType
  paramData(i: number): NumericArray
  paramDataAsync(i: number): Promise<NumericArray>
  paramTrainable(i: number): boolean
  setParamTrainable(i: number, trainable: boolean): this
  bufName(i: number): string
  bufRole(i: number): number
  bufShape(i: number): Shape
  bufCurrentShape(i: number): Shape
  bufShapeBounds(i: number): ShapeBounds
  bindings(): ModelBinding[]
  entrypoints(): Entrypoint[]
  summary(): string
  bufDtype(i: number): DType
  bufData(i: number): NumericArray
  bufDataAsync(i: number): Promise<NumericArray>
  bufTrainable(i: number): boolean
  setBufTrainable(i: number, trainable: boolean): this
  findBuf(name: string): number
  setTrainable(name: string, trainable: boolean): this
  setMetadata(key: string, value: string): void
  getMetadata(key: string): string | null
  defineModules(modules: readonly ModelModule[]): this
  setDeviceMap(deviceMap: DeviceMap): this
  setDeviceMapAsync(deviceMap: DeviceMap): Promise<this>
  place(device: string | DeviceMap): this
  placeAsync(device: string | DeviceMap): Promise<this>
  readBuffer(name: string): NumericArray
  readBufferAsync(name: string): Promise<NumericArray>
  writeBuffer(name: string, data: NumericArray): this
  writeBufferAsync(name: string, data: NumericArray): Promise<this>
  forward(io: Inputs): Outputs
  forwardAsync(io: Inputs): Promise<Outputs>
  call(entrypoint: string, io: Inputs, options?: Options): Outputs
  callAsync(entrypoint: string, io: Inputs, options?: Options): Promise<Outputs>
  trainStep(io: Inputs, entrypoint?: string): number
  trainStepAsync(io: Inputs, entrypoint?: string): Promise<number>
  setOptimizer(kind: OptimizerKind, lr?: number, beta1?: number, beta2?: number, eps?: number,
               weightDecay?: number, momentum?: number, nesterov?: boolean, classic?: boolean): this
  setOptimizerGroups(groups: readonly ParameterGroup[]): this
  setOptimizerGroupsAsync(groups: readonly ParameterGroup[]): Promise<this>
  setLearningRate(lr: number): this
  setLearningRateAsync(lr: number): Promise<this>
  resetTransient(): this
  resetTransientAsync(): Promise<this>
  fit(io: Inputs, options?: FitOptions): number[]
  fitAsync(io: Inputs, options?: FitOptions): Promise<number[]>
  exportIR(): Uint8Array
  exportProgram(): Uint8Array
  exportProgramAsync(): Promise<Uint8Array>
  exportWeights(options?: Options): Uint8Array
  exportWeightsAsync(options?: Options): Promise<Uint8Array>
  importWeights(bytes: Bytes): void
  importWeightsAsync(bytes: Bytes): Promise<void>
  saveBundle(options?: Options): Uint8Array
  saveBundleAsync(options?: Options): Promise<Uint8Array>
  save(destination?: Path | Options | null, options?: Options): Uint8Array
  saveAsync(destination?: Path | Options | null, options?: Options): Promise<Uint8Array>
  free(): MaybeAsync
  dispose(): MaybeAsync
}
export interface Constants {
  readonly ROLE_PARAM: number
  readonly ROLE_INPUT: number
  readonly ROLE_TARGET: number
  readonly ROLE_OUTPUT: number
  readonly ROLE_AUX: number
  readonly OPTIM_NONE: number
  readonly OPTIM_SGD: number
  readonly OPTIM_ADAM: number
  readonly OPTIM_ADAMW: number
}
// Include platform sources only when their declarations are available.
type HostType<K extends string> = typeof globalThis extends Record<K, {prototype: infer T}> ? T : never
type HFSource = string | HostType<'URL'> | HostType<'Blob'> | Bytes
  | {size: number, read(offset: number, length: number): Bytes | Promise<Bytes>}
type HFOptions = {maxBatch?: number, maxSeqLen?: number}
export interface ModelConstructor<Path extends string = string> extends Constants {
  readonly EXPORT_WEIGHTS_PARAMS: 1
  readonly EXPORT_WEIGHTS_OPTIMIZER: 2
  readonly EXPORT_WEIGHTS_DEFAULT: 3
  new <I extends Bindings, O extends ModelValues, T extends Bindings, State, C extends Controls = {}>(
    ...args: CaptureArgs<I, O, T, State, C>
  ): Model<Path>
  new (spec: TensorSpec): Model<Path>
  new (config: Options & {format: 'poly.modeldef@1', type: string}): Model<Path>
  load(source: Bytes | Path): Model<Path>
  fromBundle(bytes: Bytes): Model<Path>
  fromIR(ir: Bytes, weights: Bytes): Model<Path>
  fromProgram(program: Bytes, weights: Bytes): Model<Path>
  fromProgramAsync(program: Bytes, weights: Bytes): Promise<Model<Path>>
  fromBindings(bindings: unknown[], entries: unknown[], modules?: unknown[]): Model<Path>
  fromBindingsAsync(bindings: unknown[], entries: unknown[], modules?: unknown[]): Promise<Model<Path>>
  fromCallable<I extends Bindings, O extends ModelValues, T extends Bindings, State, C extends Controls = {}>(
    ...args: CaptureArgs<I, O, T, State, C>
  ): Model<Path>
  fromCallableAsync<I extends Bindings, O extends ModelValues, T extends Bindings, State, C extends Controls = {}>(
    ...args: CaptureArgs<I, O, T, State, C>
  ): Promise<Model<Path>>
  fromTensors(spec: TensorSpec): Promise<Model<Path>>
  planHF(files: readonly string[], index?: string | object | null): {
    format: 'safetensors' | 'pytorch', index: string | null, files: string[]
  }
  fromHF(config: Bytes, weights: readonly Bytes[], options?: HFOptions): Model<Path>
  fromHFAsync(config: string | Bytes, weights: readonly HFSource[],
              options?: HFOptions & {signal?: HostType<'AbortSignal'>}): Promise<Model<Path>>
  fromGGUF(bytes: Bytes, options?: Options): Model<Path>
  fromONNX(bytes: Bytes, options?: Options): Model<Path>
}
export interface Tokenizer {
  readonly vocabSize: number
  readonly bosId: number
  readonly eosId: number
  encode(text: string): ArrayLike<number>
  decode(ids: ArrayLike<number>): string
  free(): void
}
export interface Layer {
  call(x: Tensor): Tensor
}
interface WeightedLayer extends Layer {
  weight: Tensor
  bias: Tensor | null
}
interface Conv1dFactory {
  (inputs: number, outputs: number, kernelSize: number, options?: Options): WeightedLayer
  new (inputs: number, outputs: number, kernelSize: number, options?: Options): WeightedLayer
}
interface BatchNorm extends Layer {
  weight: Tensor | null
  bias: Tensor | null
  numBatchesTracked: Tensor
  runningMean?: Tensor
  runningVar?: Tensor
  calcStats(x: Tensor): [Tensor, Tensor]
}
interface LSTMCell {
  weightIh: Tensor
  weightHh: Tensor
  biasIh: Tensor | null
  biasHh: Tensor | null
  call(x: Tensor, state?: readonly [Tensor, Tensor] | null): [Tensor, Tensor]
}
export interface OptimizerGroup {
  readonly params: Tensor[]
  readonly buffers: Tensor[]
  step(): void
  stepAsync(): Promise<void>
  scheduleStep(): Tensor[]
  schedule_step(): Tensor[]
  zeroGrad(): void
  zero_grad(): void
  dispose(): Promise<void>
}
export interface Optimizer extends OptimizerGroup {
  readonly fused: boolean
  lr: Tensor
}
type OptimizerFactory = new (params: Tensor[], lrOrOptions?: number | Options) => Optimizer
interface State {
  getParameters(model: object): Tensor[]
  getStateDict(model: object): Bindings
  loadStateDict(model: object, state: Bindings, options?: Options): Tensor[]
  loadStateDictAsync(model: object, state: Bindings, options?: Options): Promise<Tensor[]>
}
export interface NN extends State {
  Linear: new (inputs: number, outputs: number, options?: {bias?: boolean}) => WeightedLayer
  Embedding: new (vocabSize: number, embedDim: number) => Layer & { weight: Tensor }
  Dropout: new (p?: number) => Layer
  LayerNorm: new (shape: number | Shape, options?: Options) => Layer
  LayerNorm2d: NN['LayerNorm']
  RMSNorm: new (dim: number, options?: Options) => Layer
  BatchNorm: new (features: number, options?: Options) => BatchNorm
  BatchNorm2d: NN['BatchNorm']
  BatchNorm3d: NN['BatchNorm']
  LSTMCell: new (inputs: number, hidden: number, options?: {bias?: boolean}) => LSTMCell
  gatedDeltaRule(q: Tensor, k: Tensor, v: Tensor, logDecay: Tensor, beta: Tensor, state?: Tensor | null,
                 options?: {chunkSize?: number, normalizeQk?: boolean}): [Tensor, Tensor]
  InstanceNorm: NN['RMSNorm']
  GroupNorm: new (groups: number, channels: number, options?: Options) => Layer
  Conv1d: Conv1dFactory
  ConvTranspose1d: Conv1dFactory
  Conv2d: new (inputs: number, outputs: number, kernelSize: number | Shape, options?: Options) => WeightedLayer
  ConvTranspose2d: NN['Conv2d']
  SGD: OptimizerFactory
  Adam: OptimizerFactory
  AdamW: OptimizerFactory
  state: State
  Optimizer: abstract new (params: Tensor[], lr?: number | Tensor, options?: Options) => Optimizer
  OptimizerGroup: new (...optimizers: Optimizer[]) => OptimizerGroup
  optim: Record<'SGD' | 'Adam' | 'AdamW' | 'LARS' | 'LAMB' | 'RMSprop' | 'Muon', OptimizerFactory> & {
    Optimizer: NN['Optimizer']
    OptimizerGroup: NN['OptimizerGroup']
  }
}

export interface JitFunction<A extends unknown[], R> {
  (...args: A): R
  async(...args: A): Promise<Awaited<R>>
  callAsync(...args: A): Promise<Awaited<R>>
  readonly scheduleCount: number
  reset(): void
  dispose(): MaybeAsync
  stats(): Options
}
export interface Compiled<A extends Tensor[], R> {
  call(...args: A): R
  run(inputs: A): R
  stats(): Options
  dispose(): MaybeAsync
}
/** Generated Node addon. The runtime supplies the opaque native handles. */
export interface NativeExtension {
  abi(): number
  manifest(): string
  bind(resolver: unknown): boolean
  build(context: unknown, inputs: unknown[], values: number[]): unknown[]
}
// TypeScript's WebAssembly.Module is empty. Its optional runtime tag accepts
// compiled modules without admitting paths or requiring DOM types in Node.
type CompiledWasmModule = { readonly [Symbol.toStringTag]?: 'WebAssembly.Module' }
type ExtensionSource<Path> = ArrayBuffer | ArrayBufferView | CompiledWasmModule
  | ([Path] extends [never] ? never : NativeExtension)
type ExtensionMethods = Record<string, (...args: unknown[]) => unknown>
type MethodTable<T> = Record<keyof T, (...args: never[]) => unknown>
export interface Extension<Methods extends MethodTable<Methods> = ExtensionMethods> {
  /** Present only for stateful authors. Supply the method signatures from the author's manifest. */
  readonly methods?: Readonly<Methods>
  build(tensors?: readonly Tensor[], values?: readonly number[]): Tensor[]
  dispose(): MaybeAsync
}
export interface TrainingFlag {
  readonly key: 'TRAINING'
  get value(): boolean
  set value(value: TrainingMode)
}
export interface Runtime<Path extends string = string> extends Constants {
  readonly TRAINING: TrainingFlag
  Context<R>(options: {TRAINING: TrainingMode}, fn: () => R & (Extract<R, PromiseLike<unknown>> extends never ? unknown : never)): R
  ContextAsync<R>(options: {TRAINING: TrainingMode}, fn: () => R): Promise<Awaited<R>>
  readonly core: 'native' | 'wasm'
  readonly device: string
  readonly caps: Options
  readonly supportsModel: boolean
  defaultFloat: DType
  defaultInt: DType
  /** Compiler policy setters require an idle runtime and signed 32-bit integers. */
  debug: number
  maxKernelBuffers: number
  transcendental: number
  beam: number
  /** Shared compiler setting. Reads return -1 for static and 0 for heuristic. */
  get tune(): number
  set tune(value: number | 'static' | 'heuristic')
  beamCompare: number
  ignoreBeamCache: number
  noopt: number
  Tensor: TensorConstructor
  Model: ModelConstructor<Path>
  Tokenizer: {
    fromGGUF(bytes: Bytes): Tokenizer
    fromJSON(bytes: Bytes, options?: Options): Tokenizer
  }
  nn: NN
  linalg: Linalg
  optim: NN['optim']
  models: {
    MLP(options: Options): Model<Path>
    MLPAsync(options: Options): Promise<Model<Path>>
    list(): {name: string, constructible: boolean, hf: boolean, gguf: boolean}[]
  }
  uop: {
    key(value: UOp): string
    shape(value: UOp): Shape
    dtype(value: UOp): DType | null
    op(value: UOp): number
    hasBufferIdentity(value: UOp): boolean
  }
  jit<A extends unknown[], R>(fn: (...args: A) => R, options?: Options): JitFunction<A, R>
  jitAsync<A extends unknown[], R>(fn: (...args: A) => R, options?: Options): (...args: A) => Promise<Awaited<R>>
  function<A extends Tensor[], R>(fn: (...args: A) => R, options?: Options): (...args: A) => R
  loadExtension<Methods extends MethodTable<Methods> = ExtensionMethods>(
    source: ExtensionSource<Path>
  ): Promise<Extension<Methods>>
  compile<A extends Tensor[], R>(fn: (...args: A) => R, inputs: A, opts?: Options): Compiled<A, R>
  compileAsync<A extends Tensor[], R>(fn: (...args: A) => R, inputs: A, opts?: Options): Promise<Compiled<A, Promise<Awaited<R>>>>
  withLogical<R>(mode: LogicalPolicy, fn: () => R): R
  stats(): {core: string, device: string, caps: Options, coreStats: Record<string, number> | null, jit: Options | null}
  canRun(query: Options): boolean
  collect(): void
  clearScheduleCache(): void
  /** Release schedules and compiled kernels after pending device work finishes. */
  clearCaches(): void
  resetCounters(): void
  dispose(): MaybeAsync
}
