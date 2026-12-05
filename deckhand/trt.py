"""Optional resident TensorRT runtime for Deckhand's Discogs-EffNet graph.

Build this engine on the intended Jetson with its installed trtexec:

    trtexec --onnx=discogs-effnet-bsdynamic-1.onnx --saveEngine=discogs-effnet-fp32.plan \
        --noTF32 --minShapes=melspectrogram:1x128x96 --optShapes=melspectrogram:4x128x96 \
        --maxShapes=melspectrogram:4x128x96 --memPoolSize=workspace:256 --skipInference

Set DECKHAND_TRT_ENGINE to the absolute path of that trusted, local plan.
The TensorRT Python bindings must be visible to the service interpreter.
"""

import ctypes as C
from ctypes.util import find_library
import logging
from pathlib import Path
from threading import Lock

import numpy as np


LOG = logging.getLogger(__name__)
SHAPES = {"melspectrogram": (128, 96), "activations": (400,), "embeddings": (1280,)}
BATCH_LIMIT = 4


class _Cuda:
    """Small typed interface to the system CUDA 12 runtime."""

    def __init__(self):
        self.lib = C.CDLL(find_library("cudart") or "libcudart.so.12")
        ptr = C.c_void_p
        out = C.POINTER(ptr)
        prototypes = {
            "cudaSetDevice": [C.c_int],
            "cudaStreamCreate": [out],
            "cudaStreamSynchronize": [ptr],
            "cudaStreamDestroy": [ptr],
            "cudaMalloc": [out, C.c_size_t],
            "cudaMallocHost": [out, C.c_size_t],
            "cudaFree": [ptr],
            "cudaFreeHost": [ptr],
            "cudaMemcpyAsync": [ptr, ptr, C.c_size_t, C.c_int, ptr],
        }
        for name, args in prototypes.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = C.c_int
        self.lib.cudaGetErrorString.argtypes = [C.c_int]
        self.lib.cudaGetErrorString.restype = C.c_char_p

    def call(self, name, *args):
        error = getattr(self.lib, name)(*args)
        if error:
            message = self.lib.cudaGetErrorString(error)
            raise RuntimeError(f"{name} failed ({error}): {message!r}")


def _check_parity(scores, vectors, cpu_scores, cpu_vectors):
    if not all(np.isfinite(a).all() for a in (scores, vectors, cpu_scores, cpu_vectors)):
        raise ValueError("Nonfinite TensorRT or reference result")
    diff = float(np.abs(scores - cpu_scores).max())
    norm = np.linalg.norm(vectors, axis=1) * np.linalg.norm(cpu_vectors, axis=1)
    cosine = float(np.min(np.sum(vectors * cpu_vectors, axis=1) / np.maximum(1e-10, norm)))
    if diff > 0.015 or cosine < 0.999:
        raise ValueError(f"TensorRT parity failed: style error {diff:.5f}, cosine {cosine:.6f}")
    return diff, cosine


class TensorRTSession:
    def __init__(self, path: Path, reference):
        import tensorrt as trt

        self.lock = Lock()
        self.reference = reference
        self.cuda = _Cuda()
        self.device = {}
        self.host_ptr = {}
        self.host = {}
        self.stream = C.c_void_p()
        self.verified_batches = set()
        self.runs = 0
        self.closed = False
        try:
            self.cuda.call("cudaSetDevice", 0)
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            if self.engine is None:
                raise ValueError("TensorRT could not deserialize this engine on this board")
            names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
            if names != SHAPES.keys():
                raise ValueError(f"Unexpected TensorRT inputs/outputs: {names}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("TensorRT could not allocate an execution context")
            self.cuda.call("cudaStreamCreate", C.byref(self.stream))
            for name, tail in SHAPES.items():
                intended = trt.TensorIOMode.INPUT if name == "melspectrogram" else trt.TensorIOMode.OUTPUT
                if (self.engine.get_tensor_mode(name) != intended or self.engine.get_tensor_dtype(name) != trt.float32
                        or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                        or self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE):
                    raise ValueError(f"Unsupported TensorRT I/O format for {name}")
                shape = (BATCH_LIMIT, *tail)
                elements = int(np.prod(shape))
                self.device[name], self.host_ptr[name] = C.c_void_p(), C.c_void_p()
                self.cuda.call("cudaMalloc", C.byref(self.device[name]), elements * 4)
                self.cuda.call("cudaMallocHost", C.byref(self.host_ptr[name]), elements * 4)
                data = (C.c_float * elements).from_address(self.host_ptr[name].value)
                self.host[name] = np.ctypeslib.as_array(data).reshape(shape)
                if not self.context.set_tensor_address(name, self.device[name].value):
                    raise RuntimeError(f"TensorRT rejected the buffer for {name}")
        except Exception:
            self.close()
            raise

    def get_providers(self):
        return ["NativeTensorRT"]

    def run(self, outputs, inputs):
        batch = np.asarray(inputs["melspectrogram"], dtype="f4")
        if batch.ndim != 3 or batch.shape[1:] != SHAPES["melspectrogram"] or not 1 <= len(batch) <= BATCH_LIMIT:
            raise ValueError(f"Unsupported TensorRT batch {batch.shape}")
        with self.lock:
            if self.closed:
                raise RuntimeError("TensorRT session is closed")
            self.cuda.call("cudaSetDevice", 0)
            if not self.context.set_input_shape("melspectrogram", batch.shape):
                raise ValueError(f"Engine profile does not support batch {len(batch)}")
            for name, tail in SHAPES.items():
                if tuple(self.context.get_tensor_shape(name)) != (len(batch), *tail):
                    raise ValueError(f"Unexpected runtime tensor shape for {name}")
            np.copyto(self.host["melspectrogram"][:len(batch)], batch)
            self.cuda.call("cudaMemcpyAsync", self.device["melspectrogram"], self.host_ptr["melspectrogram"],
                           batch.nbytes, 1, self.stream)
            if not self.context.execute_async_v3(self.stream.value):
                raise RuntimeError("TensorRT rejected execution")
            for name in ("activations", "embeddings"):
                self.cuda.call("cudaMemcpyAsync", self.host_ptr[name], self.device[name],
                               self.host[name][:len(batch)].nbytes, 2, self.stream)
            self.cuda.call("cudaStreamSynchronize", self.stream)
            if len(batch) not in self.verified_batches:
                scores, vectors = self.reference.run(["activations", "embeddings"], inputs)
                error, cosine = _check_parity(self.host["activations"][:len(batch)],
                                               self.host["embeddings"][:len(batch)], scores, vectors)
                self.verified_batches.add(len(batch))
                LOG.info("TensorRT verified on GPU: batch=%d style_error=%.6f embedding_cosine=%.6f",
                         len(batch), error, cosine)
            self.runs += 1
            return [self.host[name][:len(batch)].copy() for name in outputs]

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.cuda.lib.cudaSetDevice(0)
            if self.stream.value:
                self.cuda.lib.cudaStreamSynchronize(self.stream)
            self.context = None
            self.engine = None
            self.runtime = None
            self.host.clear()
            for ptr in self.host_ptr.values():
                if ptr.value:
                    self.cuda.lib.cudaFreeHost(ptr)
            for ptr in self.device.values():
                if ptr.value:
                    self.cuda.lib.cudaFree(ptr)
            if self.stream.value:
                self.cuda.lib.cudaStreamDestroy(self.stream)

    def __del__(self):
        if hasattr(self, "closed"):
            self.close()
