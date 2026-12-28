import type { UnaryMethods } from './unary.js'

export type DType = 'bool' | 'int8' | 'uint8' | 'int16' | 'uint16' | 'int32' | 'uint32'
  | 'int64' | 'uint64' | 'float16' | 'bfloat16' | 'float32' | 'float64' | 'fp8e4m3' | 'fp8e5m2'
export type NumericArray = Float32Array | Float64Array | Int8Array | Int16Array | Int32Array
  | Uint8Array | Uint16Array | Uint32Array | BigInt64Array | BigUint64Array
export type Scalar = number | bigint | boolean
export type TensorData = Scalar | NumericArray | readonly TensorData[]
export type LogicalPolicy = boolean | 0 | 1 | 2 | 'never' | 'always' | 'until_realize'
export type Shape = readonly number[]
export interface TensorOptions {
  dtype?: DType
  device?: string
  logical?: LogicalPolicy
}
export interface RandomOptions extends TensorOptions {
  low?: number
  high?: number
  mean?: number
  std?: number
  contiguous?: boolean
}
export interface UOp {
  readonly op: number
  readonly key: string
  readonly src: UOp[]
  readonly isRealized: boolean
  numel(): number
  load(): UOp | null
  store(value: UOp): UOp | null
  sink(...srcs: UOp[]): UOp | null
  dispose(): void
}
type Kernel = (...sources: UOp[]) => UOp
type Operand = Tensor | Scalar
type Axes = number | Shape | null
type Dimensions = number[] | [Shape]
type Bounds = readonly (readonly [number, number] | null)[]
type Pair = [Tensor, Tensor]
type QRPairMode = 'complete' | 'reduced'
type QRMode = QRPairMode | 'r'
type MatrixOrder = number | 'fro' | 'nuc'
type LinalgMethod = 'svd' | 'svdvals' | 'eigh' | 'eigvalsh' | 'lu' | 'cholesky' | 'choleskySolve'
  | 'solve' | 'solveTriangular' | 'triangularSolve' | 'lstsq' | 'inv' | 'pinv' | 'det' | 'slogdet'
  | 'matrixRank' | 'cond' | 'norm' | 'vectorNorm' | 'matrixNorm' | 'newtonSchulz'
  | 'cholesky_solve' | 'solve_triangular' | 'triangular_solve' | 'matrix_rank'
  | 'vector_norm' | 'matrix_norm' | 'newton_schulz'
export type Linalg = {
  [K in LinalgMethod]: (x: Tensor, ...args: Parameters<Tensor[K]>) => ReturnType<Tensor[K]>
} & {
  qr(x: Tensor, options: 'r' | {mode: 'r', stable?: boolean}): Tensor
  qr(x: Tensor, options?: QRPairMode | {mode?: QRPairMode, stable?: boolean}): Pair
  qr(x: Tensor, options?: QRMode | {mode?: QRMode, stable?: boolean}): Tensor | Pair
}
type Reduction = 'mean' | 'sum' | 'none'
type ReductionOptions = Axes | {axis?: Axes, keepdim?: boolean}
type ShapeArgs<O> = Dimensions | [Shape, O] | [...number[], O]
type TensorArgs = Tensor[] | [Tensor[]]
type JoinArgs = TensorArgs | [...Tensor[], number] | [Tensor[], number]
type Factory<O = TensorOptions> = (...shape: ShapeArgs<O>) => Tensor
type Layer = ((x: Tensor) => Tensor) | {call(x: Tensor): Tensor}
type PoolOptions = { stride?: number | Shape, dilation?: number | Shape, padding?: number | Shape, ceilMode?: boolean }
type ConvOptions = PoolOptions & { groups?: number, dtype?: DType, outputPadding?: number | Shape }
type TriangularOptions = { upper?: boolean, transposeA?: boolean, unitDiagonal?: boolean }

export type TrainingMode = boolean | 0 | 1
type KeepTensor = <T extends Tensor>(tensor: T) => T
export interface TensorConstructor {
  /** Release temporary Tensors except returned values, kept values and gradients attached to surviving Tensors. */
  tidy<R>(fn: (keep: KeepTensor) => R & (Extract<R, PromiseLike<unknown>> extends never ? unknown : never)): R
  /** Build before the first await. Destruction waits for the callback and pending operations. */
  tidyAsync<R>(fn: (keep: KeepTensor) => R): Promise<Awaited<R>>
  get training(): boolean
  set training(value: TrainingMode)
  new(data: TensorData | UOp, options?: TensorOptions & {isParam?: boolean, is_param?: boolean}): Tensor
  zeros: Factory
  ones: Factory
  empty: Factory
  invalids: Factory
  full(shape: Shape | number, value: Scalar, options?: TensorOptions & {buffer?: boolean}): Tensor
  const(value: Scalar, dtype?: DType): Tensor
  zerosLike(source: Tensor, options?: TensorOptions): Tensor
  onesLike(source: Tensor, options?: TensorOptions): Tensor
  fullLike(source: Tensor, value: Scalar, options?: TensorOptions): Tensor
  arange(stop: number, options?: TensorOptions): Tensor
  arange(start: number, stop: number, step?: number | TensorOptions, options?: TensorOptions): Tensor
  linspace(start: number, stop: number, steps: number, options?: TensorOptions): Tensor
  eye(n: number, m?: number | TensorOptions, options?: TensorOptions): Tensor
  manualSeed(seed?: number): void
  manual_seed: TensorConstructor['manualSeed']
  rand: Factory<RandomOptions>
  randn: Factory<RandomOptions>
  normal: Factory<RandomOptions>
  randint(...shape: ShapeArgs<RandomOptions>): Tensor
  randint(low: number, high: number, options: RandomOptions & {shape: Shape | number}): Tensor
  randint(options: RandomOptions & {shape: Shape | number}): Tensor
  uniform: Factory<RandomOptions>
  scaledUniform: Factory<RandomOptions>
  scaled_uniform: TensorConstructor['scaledUniform']
  glorotUniform: Factory<RandomOptions>
  glorot_uniform: TensorConstructor['glorotUniform']
  kaimingNormal: Factory<RandomOptions>
  kaimingUniform: Factory<RandomOptions>
  randperm(n: number, options?: TensorOptions): Tensor
  randLike(x: Tensor, options?: RandomOptions): Tensor
  rand_like: TensorConstructor['randLike']
  cat(...inputs: JoinArgs): Tensor
  stack(...inputs: JoinArgs): Tensor
  meshgrid(...inputs: TensorArgs): Tensor[]
  einsum(formula: string, ...inputs: Tensor[]): Tensor
  einsum(formula: string, ...inputs: [...Tensor[], {dtype: DType}]): Tensor
  einsum(formula: string, inputs: readonly Tensor[], options?: {dtype: DType}): Tensor
  toTypedArrays(...inputs: TensorArgs): NumericArray[]
  toTypedArraysAsync(...inputs: TensorArgs): Promise<NumericArray[]>
}

export interface Tensor extends UnaryMethods<Tensor> {
  readonly dtype: DType
  readonly shape: number[]
  readonly ndim: number
  readonly device: string
  readonly T: Tensor
  readonly uop: UOp
  readonly uopPhysical: UOp
  readonly uopLogical: UOp | null
  readonly logicalPolicy: 'never' | 'always' | 'until_realize'
  readonly logicalState: 'available' | 'never_constructed' | 'retired' | 'unsupported_resource'
  readonly maxShape: number[]
  isParam: boolean
  is_param: boolean
  grad: Tensor | null
  is_param_(value?: boolean): Tensor
  setLogicalPolicy(policy: LogicalPolicy): Tensor
  preserveLogical(): Tensor
  size(): number[]
  size(dim: number): number
  numel(): number
  maxNumel(): number
  elementSize(): number
  isFloatingPoint(): boolean
  dispose(): void | Promise<void>
  realize(...others: Tensor[]): Tensor
  realizeAsync(...others: Tensor[]): Promise<Tensor>
  toArray(): NumericArray
  toArrayAsync(): Promise<NumericArray>
  toTypedArray(): NumericArray
  toTypedArrayAsync(): Promise<NumericArray>
  item(): number | bigint
  itemAsync(): Promise<number | bigint>
  tolist(): TensorData
  tolistAsync(): Promise<TensorData>
  detach(): Tensor
  detachAsync(): Promise<Tensor>
  contiguous(): Tensor
  contiguousBackward(): Tensor
  contiguous_backward: Tensor['contiguousBackward']
  clone(device?: string): Tensor
  cloneAsync(device?: string): Promise<Tensor>
  replace(x: Tensor): Tensor
  assign(x: Operand): Tensor
  copyFrom(data: TensorData): Tensor
  copyFromAsync(data: TensorData): Promise<Tensor>
  updateFrom(data: TensorData): Tensor
  to(device: string): Tensor
  to_(device: string): Tensor
  shard(devices: string | readonly [string], axis?: number): Tensor
  shard_(devices: string | readonly [string], axis?: number): Tensor
  shardLike(other: Tensor): Tensor
  shard_like(other: Tensor): Tensor
  customKernel(...args: [...Tensor[], Kernel | {fxn: Kernel, gradFxn?: (...args: UOp[]) => Tensor | UOp | (Tensor | UOp | null)[]}]): Tensor[]
  custom_kernel: Tensor['customKernel']
  threefry(seed: Operand): Tensor
  cpu(): Tensor
  cuda(): Tensor
  constLike(value: Scalar, dtype?: DType): Tensor
  const_like: Tensor['constLike']
  add(other: Operand, reverse?: boolean): Tensor
  sub: Tensor['add']
  mul: Tensor['add']
  mod: Tensor['add']
  pow: Tensor['add']
  bitwiseAnd: Tensor['add']
  bitwiseOr: Tensor['add']
  bitwiseXor: Tensor['add']
  lshift: Tensor['add']
  rshift: Tensor['add']
  div(other: Operand, roundingMode?: 'floor' | 'trunc' | null, reverse?: boolean): Tensor
  floorDiv(other: Operand): Tensor
  fmod(other: Operand): Tensor
  maskedFill(mask: Tensor, value: Operand): Tensor
  lt(other: Operand): Tensor
  le(other: Operand): Tensor
  gt(other: Operand): Tensor
  ge(other: Operand): Tensor
  eq(other: Operand): Tensor
  ne(other: Operand): Tensor
  where(x: Operand, y: Operand): Tensor
  maximum(other: Operand): Tensor
  minimum(other: Operand): Tensor
  clamp(lo?: Operand | null, hi?: Operand | null): Tensor
  clip: Tensor['clamp']
  cast(dtype: DType): Tensor
  bitcast(dtype: DType): Tensor
  half(): Tensor
  double(): Tensor
  triu(diagonal?: Operand): Tensor
  tril(diagonal?: Operand): Tensor
  sqrt(): Tensor
  exp2(): Tensor
  log2(): Tensor
  reciprocal(): Tensor
  trunc(): Tensor
  sin(): Tensor
  ndtri_exp: Tensor['ndtriExp']
  log_erfcx: Tensor['logErfcx']
  log_ndtr: Tensor['logNdtr']
  isinf(positive?: boolean, negative?: boolean): Tensor
  isclose(other: Operand, options?: {rtol?: number, atol?: number, equalNan?: boolean}): Tensor
  copysign(other: Operand): Tensor
  lerp(end: Operand, weight: Operand): Tensor
  leakyRelu(slope?: number): Tensor
  gelu(approximate?: 'none' | 'tanh'): Tensor
  swish(): Tensor
  elu(alpha?: number): Tensor
  celu(alpha?: number): Tensor
  selu(alpha?: number, gamma?: number): Tensor
  softplus(beta?: number): Tensor
  hardtanh(min?: number, max?: number): Tensor
  hardsigmoid(alpha?: number, beta?: number): Tensor
  softmax(axis?: number, dtype?: DType | null): Tensor
  logSoftmax: Tensor['softmax']
  softmin: Tensor['softmax']
  reshape(...shape: Dimensions): Tensor
  view: Tensor['reshape']
  permute(...order: Dimensions): Tensor
  expand(...shape: Dimensions): Tensor
  shrink(bounds: Bounds): Tensor
  shrinkTo(...shape: Dimensions): Tensor
  padTo(...shape: Dimensions): Tensor
  pad(bounds: Bounds | Shape, mode?: string, value?: Scalar): Tensor
  flip(...axes: Dimensions): Tensor
  transpose(dim0?: number, dim1?: number): Tensor
  squeeze(dim?: number): Tensor
  unsqueeze(dim: number): Tensor
  flatten(start?: number, end?: number): Tensor
  unflatten(dim: number, sizes: Shape): Tensor
  repeat(...repeats: Dimensions): Tensor
  repeatInterleave(repeats: number, dim?: number | null): Tensor
  repeat_interleave: Tensor['repeatInterleave']
  sum(axis?: Axes, keepdim?: boolean, dtype?: DType): Tensor
  prod: Tensor['sum']
  mean(axis?: Axes, keepdim?: boolean): Tensor
  min(axis?: ReductionOptions, keepdim?: boolean): Tensor
  max: Tensor['min']
  all: Tensor['min']
  any: Tensor['min']
  cumsum(axis?: number): Tensor
  cumprod(axis?: number): Tensor
  cummax(axis?: number): Tensor
  cummin(axis?: number): Tensor
  logsumexp(axis?: Axes, keepdim?: boolean): Tensor
  logcumsumexp(axis?: number): Tensor
  logaddexp(other: Operand): Tensor
  normalize(options?: {p?: number, dim?: number, eps?: number}): Tensor
  var(axis?: Axes, keepdim?: boolean, correction?: number): Tensor
  std: Tensor['var']
  stdMean(axis?: Axes, keepdim?: boolean, correction?: number): Pair
  argmin(axis?: number | null, keepdim?: boolean): Tensor
  argmax: Tensor['argmin']
  diagonal(offset?: number, dim1?: number, dim2?: number): Tensor
  unfold(dim: number, size: number, step: number): Tensor
  meshgrid(...inputs: Tensor[]): Tensor[]
  roll(shifts: number | Shape, dims?: Axes): Tensor
  sort(dim?: number, descending?: boolean): Pair
  argsort(dim?: number, descending?: boolean): Tensor
  topk(k: number, dim?: number, largest?: boolean, sorted?: boolean): Pair
  maskedSelect(mask: Tensor, size?: number | null, fillValue?: number | bigint): Tensor
  masked_select(mask: Tensor, size?: number | null, fillValue?: number | bigint): Tensor
  maskedSelectAsync(mask: Tensor, size?: number | null, fillValue?: number | bigint): Promise<Tensor>
  nonzero(size?: number | null, fillValue?: number | bigint): Tensor
  nonzeroAsync(size?: number | null, fillValue?: number | bigint): Promise<Tensor>
  multinomial(numSamples?: number, replacement?: boolean): Tensor
  gather(dim: number, index: Tensor): Tensor
  takeAlongAxis(index: Tensor, axis: number): Tensor
  oneHot(numClasses: number): Tensor
  one_hot: Tensor['oneHot']
  scatter(dim: number, index: Tensor, src: Operand, reduce?: string): Tensor
  scatterReduce(dim: number, index: Tensor, src: Operand, reduce: string, includeSelf?: boolean): Tensor
  scatter_reduce: Tensor['scatterReduce']
  dot(w: Tensor, dtype?: DType): Tensor
  matmul(other: Tensor, reverse?: boolean, dtype?: DType): Tensor
  newtonSchulz(steps: number, params: readonly number[] | Float64Array, eps?: number): Tensor
  newton_schulz: Tensor['newtonSchulz']
  svd(fullMatrices?: boolean): [Tensor, Tensor, Tensor]
  eigvalsh(uplo?: 'L' | 'U'): Tensor
  matrixRank(options?: {atol?: number, rtol?: number, hermitian?: boolean}): Tensor
  matrix_rank: Tensor['matrixRank']
  vectorNorm(ord?: number, dim?: Axes, keepdim?: boolean): Tensor
  vector_norm: Tensor['vectorNorm']
  matrixNorm(ord?: MatrixOrder, dim?: readonly [number, number], keepdim?: boolean): Tensor
  matrix_norm: Tensor['matrixNorm']
  norm(ord?: MatrixOrder | null, dim?: Axes, keepdim?: boolean): Tensor
  cond(p?: MatrixOrder | null): Tensor
  lu(): [Tensor, Tensor, Tensor]
  slogdet(): Pair
  qr(options: 'r' | {mode: 'r', stable?: boolean}): Tensor
  qr(options?: QRPairMode | {mode?: QRPairMode, stable?: boolean}): Pair
  qr(options?: QRMode | {mode?: QRMode, stable?: boolean}): Tensor | Pair
  triangularSolve(b: Tensor, options?: TriangularOptions): Tensor
  solveTriangular: Tensor['triangularSolve']
  triangular_solve(b: Tensor, upper?: boolean, transpose_a?: boolean, unit_diagonal?: boolean): Tensor
  solve_triangular: Tensor['triangular_solve']
  cholesky(options?: {upper?: boolean}): Tensor
  choleskySolve(b: Tensor, options?: {upper?: boolean}): Tensor
  cholesky_solve(b: Tensor, upper?: boolean): Tensor
  solve(b: Tensor): Tensor
  eigh(uplo?: 'L' | 'U'): Pair
  pinv(rcond?: number): Tensor
  lstsq(b: Tensor, rcond?: number): Tensor
  linear(weight: Tensor, bias?: Tensor | null, dtype?: DType): Tensor
  sequential(layers: Layer[]): Tensor
  maxPool2d(kernelSize: number | Shape, options: PoolOptions & {returnIndices: true}): Pair
  maxPool2d(kernelSize?: number | Shape, options?: PoolOptions & {returnIndices?: false}): Tensor
  maxPool2d(kernelSize: number | Shape, options: PoolOptions & {returnIndices: boolean}): Tensor | Pair
  max_pool2d<I extends boolean = false>(kernelSize?: number | Shape, stride?: number | Shape | null,
    dilation?: number | Shape, padding?: number | Shape, ceilMode?: boolean, returnIndices?: I): I extends true ? Pair : Tensor
  avg_pool2d(kernelSize?: number | Shape, stride?: number | Shape | null, dilation?: number | Shape,
    padding?: number | Shape, ceilMode?: boolean, countIncludePad?: boolean): Tensor
  max_unpool2d(indices: Tensor, kernelSize?: number | Shape, stride?: number | Shape | null,
    dilation?: number | Shape, padding?: number | Shape, outputSize?: Shape): Tensor
  conv_transpose2d(weight: Tensor, bias?: Tensor | null, groups?: number, stride?: number | Shape,
    dilation?: number | Shape, padding?: number | Shape, outputPadding?: number | Shape): Tensor
  scaled_dot_product_attention(key: Tensor, value: Tensor, attnMask?: Tensor | null,
    dropoutP?: number, isCausal?: boolean, enableGqa?: boolean): Tensor
  triangular_solve(b: Tensor, upper?: boolean, transposeA?: boolean, unitDiagonal?: boolean): Tensor
  cholesky_solve(b: Tensor, upper?: boolean): Tensor
  avgPool2d(kernelSize?: number | Shape, options?: PoolOptions & {countIncludePad?: boolean}): Tensor
  maxUnpool2d(indices: Tensor, kernelSize?: number | Shape, options?: PoolOptions): Tensor
  interpolate(size: number | Shape, options?: {mode?: string, alignCorners?: boolean}): Tensor
  conv2d(weight: Tensor, bias?: Tensor | null, options?: ConvOptions | number,
         stride?: number | Shape, dilation?: number | Shape, padding?: number | Shape, dtype?: DType): Tensor
  convTranspose2d(weight: Tensor, bias?: Tensor | null, options?: ConvOptions): Tensor
  batchnorm(weight: Tensor | null, bias: Tensor | null, mean: Tensor, invstd: Tensor, axis?: Axes): Tensor
  rmsnorm(axis?: Axes, eps?: number): Tensor
  layernorm(axis?: Axes, eps?: number): Tensor
  dropout(p?: number): Tensor
  scaledDotProductAttention(key: Tensor, value: Tensor, options?: {attnMask?: Tensor, dropoutP?: number, isCausal?: boolean, enableGqa?: boolean}): Tensor
  sampleLogits(options?: {temperature?: number, topK?: number, keepdim?: boolean}): Tensor
  crossEntropy(target: Tensor, reduction?: Reduction, labelSmoothing?: number, axis?: number): Tensor
  binaryCrossEntropy(target: Tensor, reduction?: Reduction): Tensor
  binaryCrossEntropyLogits(target: Tensor, options?: {reduction?: Reduction, posWeight?: Tensor}): Tensor
  sparseCategoricalCrossentropy(target: Tensor, options?: {ignoreIndex?: number, labelSmoothing?: number, reduction?: Reduction}): Tensor
  nllLoss(target: Tensor, options?: {weight?: Tensor, ignoreIndex?: number, reduction?: Reduction}): Tensor
  getitem(...indices: unknown[]): Tensor
  setitem(indices: unknown, value: Operand): this
  rearrange(formula: string, sizes?: Record<string, number>): Tensor
  gradient(...targets: Tensor[] | [...Tensor[], {gradient: Tensor}]): Tensor[]
  backward(gradient?: Tensor | null): Tensor
  fullLike(value: Scalar, options?: TensorOptions): Tensor
  zerosLike(options?: TensorOptions): Tensor
  onesLike(options?: TensorOptions): Tensor
  randLike(options?: RandomOptions): Tensor
  rand_like: Tensor['randLike']
  cat(...inputs: JoinArgs): Tensor
  stack(...inputs: JoinArgs): Tensor
  split(sizes: number | Shape, dim?: number): Tensor[]
  chunk(n: number, dim?: number): Tensor[]
}
