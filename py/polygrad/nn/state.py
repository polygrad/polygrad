"""nn.state — State dict utilities for polygrad (tinygrad-compatible)."""

import functools
import io
import json
import pickle
import pathlib
import struct
import tarfile
import tempfile
import zipfile
import zlib
from collections import OrderedDict

from ..dtype import dtypes
from ..helpers import DEBUG, Timing, _required_arg, prod, round_up, strides_for_shape, tqdm


# Literal pinned tinygrad/nn/state.py:35-40 safetensors dtype vocabulary.
safe_dtypes = {
    "BOOL": dtypes.bool,
    "I8": dtypes.int8,
    "U8": dtypes.uint8,
    "I16": dtypes.int16,
    "U16": dtypes.uint16,
    "I32": dtypes.int32,
    "U32": dtypes.uint32,
    "I64": dtypes.int64,
    "U64": dtypes.uint64,
    "F8_E4M3": dtypes.fp8e4m3,
    "F8_E5M2": dtypes.fp8e5m2,
    "F16": dtypes.float16,
    "BF16": dtypes.bfloat16,
    "F32": dtypes.float32,
    "F64": dtypes.float64,
}
inverse_safe_dtypes = {dtype: code for code, dtype in safe_dtypes.items()}


class TensorIO(io.RawIOBase):
    def __init__(self, t=..., *, tensor=...):
        from ..dtype import dtypes, to_dtype

        tensor = _required_arg(t, tensor, 't', 'tensor')
        if tensor.ndim != 1 or to_dtype(tensor.dtype) != dtypes.uint8:
            raise ValueError("Tensor must be 1d and of dtype uint8!")
        self._position, self._tensor = 0, tensor

    def readable(self):
        return True

    def read(self, size=-1):
        buf = super().read(size)
        if buf is None:
            raise ValueError("io.RawIOBase.read returned None")
        return buf

    def readinto(self, buffer):
        data = self._tensor[self._position : self._position + len(buffer)].data()
        buffer[: len(data)] = data
        self._position += len(data)
        return len(data)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self._position = min(
            len(self._tensor),
            max(
                0, [offset, self._position + offset, len(self._tensor) + offset][whence]
            ),
        )
        return self._position

    def __enter__(self):
        return self

    def write(self, value):
        raise io.UnsupportedOperation("TensorIO.write not supported")

    def writelines(self, lines):
        raise io.UnsupportedOperation("TensorIO.writelines not supported")


def _bind_runtime(runtime):
    from types import SimpleNamespace
    from ..tensor import Tensor

    def bind_loader(function):
        @functools.wraps(function)
        def load(filename):
            runtime._check_live()
            if not isinstance(filename, Tensor):
                filename = Tensor(pathlib.Path(filename), _ctx=runtime._ctx)
            if filename._ctx != runtime._ctx:
                raise ValueError('state source belongs to another Runtime')
            return function(filename)
        return load

    @functools.wraps(safe_save)
    def save(tensors, fn, metadata=None):
        runtime._check_live()
        if any(t._ctx != runtime._ctx for t in tensors.values()):
            raise ValueError('state source belongs to another Runtime')
        return safe_save(tensors, fn, metadata)

    @functools.wraps(load_state_dict)
    def load_into(model, state_dict, *args, **kwargs):
        runtime._check_live()
        tensors = [*get_state_dict(model).values(), *get_state_dict(state_dict).values()]
        if any(t._ctx != runtime._ctx for t in tensors):
            raise ValueError('state destination or source belongs to another Runtime')
        return load_state_dict(model, state_dict, *args, **kwargs)

    return SimpleNamespace(get_state_dict=get_state_dict, get_parameters=get_parameters,
        load_state_dict=load_into, TensorIO=TensorIO, safe_save=save, safe_load=bind_loader(safe_load),
        safe_load_metadata=bind_loader(safe_load_metadata), torch_load=bind_loader(torch_load),
        zip_extract=bind_loader(zip_extract), tar_extract=bind_loader(tar_extract))


def accept_filename(func):
    @functools.wraps(func)
    def wrapper(filename):
        from ..tensor import Tensor

        return func(
            Tensor(pathlib.Path(filename))
            if not isinstance(filename, Tensor)
            else filename
        )

    return wrapper


@accept_filename
def safe_load_metadata(tensor):
    """Load the safetensors JSON header from a file-backed uint8 Tensor."""
    data_start = int.from_bytes(tensor[0:8].data(), "little") + 8
    return tensor, data_start, json.loads(tensor[8:data_start].data().tobytes())


def safe_load(filename):
    """Load safetensors as lazy slices of the file-backed source Tensor."""
    tensor, data_start, metadata = safe_load_metadata(filename)
    data = tensor[data_start:]
    return {
        key: data[value["data_offsets"][0] : value["data_offsets"][1]]
        .bitcast(safe_dtypes[value["dtype"]])
        .reshape(value["shape"])
        for key, value in metadata.items()
        if key != "__metadata__"
    }


def safe_save(tensors, fn, metadata=None):
    """Write a safetensors state dict without widening BF16 or FP8 storage."""
    header = {'__metadata__': metadata} if metadata else {}
    offset = 0
    for name, tensor in tensors.items():
        if not isinstance(name, str) or name == '__metadata__':
            raise ValueError(f'invalid safetensors name: {name!r}')
        if tensor.dtype not in inverse_safe_dtypes:
            raise ValueError('safe_save requires concrete dtypes')
        end = offset + tensor.nbytes()
        header[name] = {'dtype': inverse_safe_dtypes[tensor.dtype], 'shape': list(tensor.shape),
                        'data_offsets': [offset, end]}
        offset = end
    raw = json.dumps(header, separators=(',', ':')).encode('utf-8')
    raw = raw.ljust(round_up(len(raw), 8), b' ')

    # A lazy source can still map fn. Replace only after every read succeeds.
    out = tempfile.NamedTemporaryFile(dir=pathlib.Path(fn).parent, delete=False)
    tmp = pathlib.Path(out.name)
    try:
        with out:
            out.write(struct.pack('<Q', len(raw)))
            out.write(raw)
            for tensor in tensors.values():
                size = tensor.nbytes()
                if size:
                    out.write(tensor._read_array((size,), 'uint8'))
        tmp.replace(fn)
    finally:
        tmp.unlink(missing_ok=True)


@accept_filename
def zip_extract(tensor):
    """Return zip members as lazy uint8 views, inflating compressed entries."""
    from ..tensor import Tensor

    files = {}
    with zipfile.ZipFile(TensorIO(tensor), "r") as archive:
        # Pinned nn/state.py:164-181 reads the local header because the central
        # directory does not carry the variable extra-field offset.
        header_contents = [
            tensor[info.header_offset + 26 : info.header_offset + 30]
            .bitcast(dtypes.uint16)
            .to("CPU")
            for info in archive.filelist
        ]
        if header_contents:
            Tensor.realize(*header_contents)
        for info, header in zip(archive.filelist, header_contents):
            file_offset = info.header_offset + 30 + sum(header.tolist())
            files[info.filename] = tensor[
                file_offset : file_offset + info.compress_size
            ]
            if info.compress_type == zipfile.ZIP_STORED:
                continue
            if info.compress_type == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(files[info.filename].data(), -15)
                files[info.filename] = Tensor(list(raw), dtype=dtypes.uint8, _ctx=tensor._ctx)
                continue
            raise NotImplementedError(f"compression {info.compress_type} not supported")
    return files


@accept_filename
def tar_extract(tensor):
    """Return regular tar members as lazy tensor views into the archive."""
    with tarfile.open(fileobj=TensorIO(tensor), mode="r") as tar:
        return {
            member.name: tensor[member.offset_data : member.offset_data + member.size]
            for member in tar
            if member.type == tarfile.REGTYPE
        }


@accept_filename
def torch_load(tensor):
    """Load PyTorch zip, tar, or legacy pickle state dictionaries."""
    # Mechanical port of pinned tinygrad/nn/state.py:203-294. Archive payloads
    # remain Tensor views until a non-contiguous stride requires materializing
    # and indexing the value on the default execution device.
    storage_source = {}
    lens = {}

    def _rebuild_tensor(storage, storage_offset, size, stride):
        return _rebuild_tensor_v2(storage, storage_offset, size, stride)

    def _rebuild_tensor_v2(
        storage,
        storage_offset,
        size,
        stride,
        requires_grad=None,
        backward_hooks=None,
        metadata=None,
    ):
        del requires_grad, backward_hooks, metadata
        lens[storage[2]] = storage[4] * storage[1].itemsize
        if storage[2] not in storage_source:
            return None
        byte_start = storage_offset * storage[1].itemsize
        # A view spans storage gaps as well as its elements. Empty views touch none.
        count = prod(size)
        span = 1 + sum((sz - 1) * st for sz, st in zip(size, stride)) if count else 0
        byte_end = byte_start + span * storage[1].itemsize
        ret = storage_source[storage[2]][byte_start:byte_end].bitcast(storage[1])
        shape_strides = [(sz, st) for sz, st in zip(size, stride) if sz != 1]
        if count and tuple(st for _, st in shape_strides) != strides_for_shape(tuple(sz for sz, _ in shape_strides)):
            assert storage[1] != dtypes.bfloat16, "can't index BF16"
            ret = ret.to(None)
            for sz, st in zip(size, stride):
                ret = ret.unfold(-1, ret.shape[-1] - (sz - 1) * st, max(st, 1))
        return ret.reshape(size)

    class Parameter:
        def __setstate__(self, state):
            self.tensor = state[0]

    deserialized_objects = {}
    intercept = {
        "HalfStorage": dtypes.float16,
        "FloatStorage": dtypes.float32,
        "BFloat16Storage": dtypes.bfloat16,
        "IntStorage": dtypes.int32,
        "BoolStorage": dtypes.bool,
        "LongStorage": dtypes.int64,
        "_rebuild_tensor": _rebuild_tensor,
        "_rebuild_tensor_v2": _rebuild_tensor_v2,
        "FloatTensor": None,
        "Parameter": Parameter,
    }
    whitelist = {"torch", "collections", "numpy", "_codecs"}

    class Dummy:
        pass

    class TorchPickle(pickle.Unpickler):
        def find_class(self, module, name):
            module_root = module.split(".")[0]
            if module_root not in whitelist:
                if DEBUG >= 2:
                    print(f"WARNING: returning Dummy for {module} {name}")
                return Dummy
            return (
                intercept[name]
                if module_root == "torch"
                else super().find_class(module, name)
            )

        def persistent_load(self, persistent_id):
            return deserialized_objects.get(persistent_id, persistent_id)

    fobj = io.BufferedReader(TensorIO(tensor))

    def passthrough_reset(value):
        return fobj.seek(0, 0) or value

    if passthrough_reset(zipfile.is_zipfile(fobj)):
        files = zip_extract(tensor)
        base_name = next(iter(files)).split("/", 1)[0]
        storage_source = {
            filename.split("/")[-1]: data
            for filename, data in files.items()
            if filename.startswith(f"{base_name}/data/")
            and not filename.endswith(".pkl")
        }
        return TorchPickle(
            io.BufferedReader(TensorIO(files[f"{base_name}/data.pkl"]), 1_000_000)
        ).load()

    if passthrough_reset(tarfile.is_tarfile(fobj)):
        files = tar_extract(tensor)
        storage_file = io.BufferedReader(TensorIO(files["storages"]), 1_000_000)
        for _ in range(TorchPickle(storage_file).load()):
            (key, _, storage_type), size = (
                TorchPickle(storage_file).load(),
                struct.unpack("<q", storage_file.read(8))[0],
            )
            byte_offset = storage_file.tell()
            storage_source[key] = files["storages"][
                byte_offset : byte_offset + size * storage_type.itemsize
            ]
            storage_file.seek(size * storage_type.itemsize, 1)
        tensor_file = io.BufferedReader(TensorIO(files["tensors"]), 1_000_000)
        for _ in range(TorchPickle(tensor_file).load()):
            (key, storage_id, _), ndim, _ = (
                TorchPickle(tensor_file).load(),
                struct.unpack("<i", tensor_file.read(4))[0],
                tensor_file.read(4),
            )
            size = struct.unpack(f"<{ndim}q", tensor_file.read(8 * ndim))
            stride = struct.unpack(f"<{ndim}q", tensor_file.read(8 * ndim))
            storage_offset = struct.unpack("<q", tensor_file.read(8))[0]
            deserialized_objects[str(key)] = _rebuild_tensor_v2(
                (None, storage_type, storage_id, None, -1),
                storage_offset,
                size,
                stride,
            )
        pickle_data = TorchPickle(
            io.BufferedReader(TensorIO(files["pickle"]), 1_000_000)
        ).load()
        return {
            key: value.tensor if isinstance(value, Parameter) else value
            for key, value in pickle_data.items()
        }

    pkl = TorchPickle(fobj)
    _, _, _, rewind, _, ids, base_offset = (
        pkl.load(),
        pkl.load(),
        pkl.load(),
        fobj.tell(),
        pkl.load(),
        pkl.load(),
        fobj.tell(),
    )
    for storage_id in ids:
        storage_source[storage_id] = tensor[
            base_offset + 8 : base_offset + 8 + lens[storage_id]
        ]
        base_offset += 8 + lens[storage_id]
    fobj.seek(rewind)
    return TorchPickle(fobj).load()


def get_parameters(obj):
    """Return every Tensor in the state dict; optimizers partition parameters and buffers."""
    return list(get_state_dict(obj).values())


def get_state_dict(obj, prefix=""):
    """Get every named Tensor path, preserving aliases like pinned tinygrad."""
    from ..tensor import Tensor

    state = {}

    def walk(value, path, active):
        if isinstance(value, Tensor):
            state[path.strip(".")] = value
            return

        # Pinned tinygrad records every path rather than globally deduplicating
        # objects. Track only the active ancestry so true cycles terminate while
        # a shared subtree is revisited under each alias path.
        identity = id(value)
        if identity in active:
            return

        if hasattr(value, "_asdict"):
            child = value._asdict()
        elif isinstance(value, OrderedDict):
            child = dict(value)
        elif hasattr(value, "__dict__"):
            child = value.__dict__
        else:
            child = value

        if not isinstance(child, (list, tuple, dict)):
            return
        active.add(identity)
        try:
            if isinstance(child, (list, tuple)):
                for i, item in enumerate(child):
                    walk(item, f"{path}{i}.", active)
            else:
                for name, item in child.items():
                    walk(item, f"{path}{name}.", active)
        finally:
            active.remove(identity)

    walk(obj, prefix, set())
    return state


def load_state_dict(model, state_dict, strict=True, verbose=True, consume=False, realize=True):
    """Load a state dict with pinned tinygrad's lazy replacement semantics."""
    # Imported here to avoid binding the package-level counter owner before
    # polygrad.__init__ finishes creating its default context.
    from .. import GlobalCounters

    start_mem_used = GlobalCounters.mem_used
    ret = []
    with Timing(
        "loaded weights in ",
        lambda et_ns: (
            f", {(used := GlobalCounters.mem_used - start_mem_used) / 1e9:.2f} GB "
            f"loaded at {used / et_ns:.2f} GB/s"
        ),
        enabled=verbose,
    ):
        model_state_dict = get_state_dict(model)
        if DEBUG >= 1 and len(state_dict) > len(model_state_dict):
            print(
                "WARNING: unused weights in state_dict",
                sorted(list(state_dict.keys() - model_state_dict.keys())),
            )
        for key, target in (progress := tqdm(
            model_state_dict.items(), disable=None if verbose else True
        )):
            progress.desc = (
                f"ram used: {GlobalCounters.mem_used / 1e9:5.2f} GB, {key:50s}: "
            )
            if key not in state_dict and not strict:
                if DEBUG >= 1:
                    print(f"WARNING: not loading {key}")
                continue
            source = state_dict[key]
            if target.shape != source.shape:
                if {(), (1,)} == {source.shape, target.shape}:
                    source = state_dict[key] = source.reshape(target.shape)
                else:
                    raise ValueError(
                        f"Shape mismatch in layer `{key}`: Expected shape {target.shape}, "
                        f"but found {source.shape} in state dict."
                    )
            if isinstance(target.device, tuple):
                target.replace(
                    source if isinstance(source.device, tuple)
                    else source.shard(target.device, target.uop.axis)
                )
            else:
                target.replace(source.to(target.device))
            if realize:
                target.realize()
            if consume:
                del state_dict[key]
            ret.append(target)
    return ret
