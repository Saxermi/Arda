"""Python bindings for Arda's public host ABI. NumPy and SciPy are optional."""
from contextlib import ExitStack
import ctypes as ct
from itertools import count
import os
from pathlib import Path
from threading import RLock


class ArdaError(RuntimeError):
    def __init__(self, status, code, message, line=0):
        super().__init__(message)
        self.status, self.code, self.line = status, code, line


class _Error(ct.Structure):
    _fields_ = [("status", ct.c_int), ("line", ct.c_int), ("code", ct.c_char * 128),
                ("message", ct.c_char * 1024)]


class _Tensor(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("bytes", ct.c_size_t), ("dtype", ct.c_uint32),
                ("rank", ct.c_uint32), ("shape", ct.c_int32 * 8)]


class _CSR(ct.Structure):
    _fields_ = [("nnz", ct.c_size_t), ("rows", ct.c_uint32), ("cols", ct.c_uint32),
                ("offsets", ct.c_void_p), ("columns", ct.c_void_p), ("values", ct.c_void_p)]


_P = ct.c_void_p
_PP = ct.POINTER(_P)
_S = ct.c_char_p
_I = ct.c_int
_U = ct.c_uint32
_Z = ct.c_size_t
_RELEASE = ct.CFUNCTYPE(None, _P)
_OWNERS = {}
_TOKENS = count(1)
_DTYPES = ("", "bool", "uint8", "int32", "int64", "float16", "bfloat16", "float32",
           "float64", "complex64", "complex128")


@_RELEASE
def _drop_owner(token):
    _OWNERS.pop(token, None)


def _load(path):
    libpath = path or os.getenv("ARDA_LIBRARY") or Path(__file__).resolve().parents[1] / "libarda.so"
    lib = ct.CDLL(os.fspath(libpath))
    signatures = {
        "abi_version": (_U,), "version": (_S,), "vm_new": (_I, _U, _U, _PP),
        "vm_limits": (_I, _P, ct.c_uint64, _Z),
        "vm_free": (_I, _P), "last_error": (ct.POINTER(_Error), _P), "collect": (_I, _P),
        "release": (None, _P), "eval": (_I, _P, _S, _S), "get": (_I, _P, _S, _PP),
        "set": (_I, _P, _S, _P), "call": (_I, _P, _P, _Z, _PP, _PP),
        "value_type": (_I, _P), "make_nil": (_I, _P, _PP),
        "tensor_copy": (_I, _P, ct.POINTER(_Tensor), _PP),
        "tensor_borrow": (_I, _P, ct.POINTER(_Tensor), _RELEASE, _P, _PP),
        "tensor_pin": (_I, _P, ct.POINTER(_Tensor), _PP),
        "tensor_clone": (_I, _P, _PP), "unpin": (None, _P),
        "csr_copy": (_I, _P, ct.POINTER(_CSR), _PP), "csr_pin": (_I, _P, ct.POINTER(_CSR), _PP),
    }
    for label, scalar in (("bool", _I), ("int", ct.c_int64), ("real", ct.c_double),
                          ("string", _S)):
        signatures["make_" + label] = (_I, _P, scalar, _PP)
        signatures["read_" + label] = (_I, _P, ct.POINTER(scalar))
    for name, (result, *params) in signatures.items():
        fn = getattr(lib, "arda_" + name)
        fn.restype, fn.argtypes = result, params
    return lib


def _text(value):
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError("Arda expects text without NUL characters")
    return value.encode("utf-8")


def _owns_arda_pin(array):
    current = array
    for _ in range(64):
        if current is None:
            return False
        if hasattr(current, "_arda_pin"):
            return True
        current = current.obj if isinstance(current, memoryview) else getattr(current, "base", None)
    return True


class VM:
    """An independent interpreter. Close its values and array views before closing it."""

    def __init__(self, library=None, *, file_io=False, gc_stress=False):
        self._lock = RLock()
        self._lib = _load(library)
        self._vm = _P()
        self._check(self._lib.arda_vm_new(1, int(file_io) | (int(gc_stress) << 1),
                                          ct.byref(self._vm)))

    def _check(self, status):
        if status == 0:
            return
        if self._vm and status in (3, 7, 8, 10):
            err = self._lib.arda_last_error(self._vm).contents
            if err.status == status and err.code:
                raise ArdaError(status, err.code.decode(), err.message.decode(errors="replace"),
                                err.line)
        labels = {1: "argument", 2: "abi", 3: "allocation", 4: "busy", 5: "not_found",
                  6: "type", 9: "unavailable", 10: "limit"}
        label = labels.get(status, "runtime_error")
        raise ArdaError(status, label, f"Arda operation failed ({label})")

    def _open(self):
        if not self._vm:
            raise ValueError("VM is closed")
        return self._vm

    def close(self):
        with self._lock:
            if self._vm:
                self._check(self._lib.arda_vm_free(self._vm))
                self._vm = _P()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_vm", None):
            self.close()

    def eval(self, source, path="<python>"):
        with self._lock:
            self._check(self._lib.arda_eval(self._open(), _text(source), _text(path)))

    def collect(self):
        with self._lock:
            self._check(self._lib.arda_collect(self._open()))

    def set_limits(self, *, instructions=0, managed_bytes=0):
        """Set per-evaluation instruction and managed memory limits. Zero selects defaults."""
        for value, size in ((instructions, 64), (managed_bytes, 8 * ct.sizeof(_Z))):
            if type(value) is not int or not 0 <= value < (1 << size):
                raise ValueError("Arda limits need nonnegative integers in range")
        with self._lock:
            self._check(self._lib.arda_vm_limits(self._open(), instructions, managed_bytes))

    def _value(self, fn, *args):
        value = Value(self, _P())
        self._check(fn(*args, ct.byref(value._ptr)))
        return value

    def get(self, name):
        with self._lock:
            return self._value(self._lib.arda_get, self._open(), _text(name))

    def set(self, name, value):
        with self._lock:
            self._check(self._lib.arda_set(self._open(), _text(name), self._own(value)))

    def _own(self, value):
        if value.vm is not self:
            raise ValueError("value belongs to another VM")
        return value._open()

    def scalar(self, value):
        with self._lock:
            ptr = self._open()
            if value is None:
                return self._value(self._lib.arda_make_nil, ptr)
            if isinstance(value, bool):
                return self._value(self._lib.arda_make_bool, ptr, value)
            if isinstance(value, int):
                if not -(1 << 63) <= value < (1 << 63):
                    raise OverflowError("value is outside Int64")
                return self._value(self._lib.arda_make_int, ptr, value)
            if isinstance(value, float):
                return self._value(self._lib.arda_make_real, ptr, value)
            if isinstance(value, str):
                return self._value(self._lib.arda_make_string, ptr, _text(value))
            raise TypeError("expected None, bool, Int64, float or str")

    def call(self, function, *args):
        with self._lock, ExitStack() as temporary:
            if isinstance(function, str):
                function = temporary.enter_context(self.get(function))
            params = [arg if isinstance(arg, Value) else temporary.enter_context(self.scalar(arg))
                      for arg in args]
            pointers = (_P * len(params))(*(self._own(value) for value in params))
            return self._value(self._lib.arda_call, self._open(), self._own(function),
                               len(params), pointers)

    def from_numpy(self, array, *, copy=None):
        """Borrow a compatible read-only ndarray or make a native packed copy."""
        import numpy as np

        array = np.asarray(array)
        dtype = array.dtype.newbyteorder("=")
        if dtype.name not in _DTYPES:
            raise TypeError(f"unsupported dtype {array.dtype}")
        if not 1 <= array.ndim <= 8 or any(dim > 2**31 - 1 for dim in array.shape):
            raise ValueError("expected rank 1–8 and Int32 extents")
        borrowable = (array.dtype.isnative and array.flags.c_contiguous and array.flags.aligned
                      and not array.flags.writeable and not _owns_arda_pin(array))
        if copy is False and not borrowable:
            raise ValueError("borrowing requires a read-only native C array with an external owner")
        borrow = borrowable and copy is not True
        if not borrow:
            array = np.require(array, dtype=dtype, requirements=("C", "A"))
        descriptor = _Tensor(array.ctypes.data, array.nbytes, _DTYPES.index(dtype.name),
                             array.ndim, (ct.c_int32 * 8)(*array.shape))
        with self._lock:
            ptr = self._open()
            if not borrow:
                return self._value(self._lib.arda_tensor_copy, ptr, ct.byref(descriptor))
            token = next(_TOKENS)
            _OWNERS[token] = array
            try:
                return self._value(self._lib.arda_tensor_borrow, ptr, ct.byref(descriptor),
                                   _drop_owner, token)
            except Exception:
                _OWNERS.pop(token, None)
                raise

    def from_scipy(self, matrix, *, copy=True):
        """Import canonical Float64 CSR with checked index conversion and no densification."""
        import numpy as np
        from scipy import sparse

        if copy is not True:
            raise ValueError("SciPy CSR import requires an explicit copy")
        if not sparse.issparse(matrix) or matrix.format != "csr" or matrix.dtype.name != "float64":
            raise TypeError("expected a Float64 SciPy CSR matrix or array")
        rows, cols = matrix.shape
        if max(rows, cols) > 2**32 - 1:
            raise OverflowError("CSR dimensions exceed UInt32")
        # Validate the Python lengths before crossing the pointer-only C boundary.
        offsets, indices, data = matrix.indptr, matrix.indices, matrix.data
        if (offsets.ndim != 1 or indices.ndim != 1 or data.ndim != 1 or offsets.size != rows + 1
                or indices.size != data.size or offsets.dtype.kind not in "iu"
                or indices.dtype.kind not in "iu" or int(offsets[-1]) != data.size
                or np.any(offsets < 0) or np.any(offsets > data.size)
                or np.any(indices < 0) or np.any(indices >= cols)):
            raise ValueError("malformed CSR buffers")
        offsets = np.require(offsets, dtype=np.uintp, requirements=("C", "A"))
        indices = np.require(indices, dtype=np.uint32, requirements=("C", "A"))
        data = np.require(data, dtype=np.float64, requirements=("C", "A"))
        descriptor = _CSR(data.size, rows, cols, offsets.ctypes.data, indices.ctypes.data,
                          data.ctypes.data)
        with self._lock:
            return self._value(self._lib.arda_csr_copy, self._open(), ct.byref(descriptor))


class _Pin:
    def __init__(self, vm, ptr):
        self.vm, self.ptr = vm, ptr

    def __del__(self):
        if self.ptr:
            with self.vm._lock:
                self.vm._lib.arda_unpin(self.ptr)

    def array(self, address, count, dtype):
        import numpy as np

        size = count * dtype.itemsize
        buf = (ct.c_ubyte * size).from_address(address) if size else (ct.c_ubyte * 0)()
        buf._arda_pin = self
        return np.frombuffer(memoryview(buf).toreadonly(), dtype=dtype, count=count)


class Value:
    """A GC root owned by the VM that created it."""

    def __init__(self, vm, ptr):
        self.vm, self._ptr = vm, ptr

    def _open(self):
        if not self._ptr:
            raise ValueError("value is closed")
        return self._ptr

    def close(self):
        with self.vm._lock:
            if self._ptr:
                self.vm._lib.arda_release(self._ptr)
                self._ptr = _P()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_ptr", None):
            self.close()

    def scalar(self):
        with self.vm._lock:
            lib, ptr = self.vm._lib, self._open()
            kind = lib.arda_value_type(ptr)
            if kind == 0:
                return None
            readers = {1: (lib.arda_read_bool, _I, bool), 2: (lib.arda_read_int, ct.c_int64, int),
                       3: (lib.arda_read_real, ct.c_double, float),
                       4: (lib.arda_read_string, _S, bytes.decode)}
            if kind not in readers:
                raise TypeError("value is not a scalar")
            read, storage, convert = readers[kind]
            result = storage()
            self.vm._check(read(ptr, ct.byref(result)))
            return convert(result.value)

    def numpy(self, *, copy=None):
        """Expose a read-only view or pack strided input when a copy is allowed."""
        import numpy as np

        with self.vm._lock:
            desc, pin = _Tensor(), _Pin(self.vm, _P())
            lib, ptr = self.vm._lib, self._open()
            status = lib.arda_tensor_pin(ptr, ct.byref(desc), ct.byref(pin.ptr))
            if status == 9 and copy is not False:
                with self.vm._value(lib.arda_tensor_clone, ptr) as packed:
                    view = packed.numpy(copy=False)
                    return view.copy() if copy is True else view
            self.vm._check(status)
            dtype = np.dtype(_DTYPES[desc.dtype])
            array = pin.array(desc.data, desc.bytes // dtype.itemsize, dtype)
            array = array.reshape(tuple(desc.shape[:desc.rank]))
            return array.copy() if copy is True else array

    def scipy(self, *, copy=False):
        """Export CSR with copied indices and optionally a shared read-only value array."""
        import numpy as np
        from scipy.sparse import csr_matrix

        with self.vm._lock:
            desc, pin = _CSR(), _Pin(self.vm, _P())
            self.vm._check(self.vm._lib.arda_csr_pin(self._open(), ct.byref(desc), ct.byref(pin.ptr)))
            dtype = np.int32 if max(desc.rows, desc.cols, desc.nnz) <= 2**31 - 1 else np.int64
            offsets = pin.array(desc.offsets, desc.rows + 1, np.dtype(np.uintp)).astype(dtype)
            indices = pin.array(desc.columns, desc.nnz, np.dtype(np.uint32)).astype(dtype)
            data = pin.array(desc.values, desc.nnz, np.dtype(np.float64))
            return csr_matrix((data.copy() if copy else data, indices, offsets),
                              shape=(desc.rows, desc.cols), copy=False)
