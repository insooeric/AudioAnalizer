"""CUDA kernels of our own for the small parts of Qwen3's layers (2026-11-25).

A layer of transformers' Qwen3 is 67 kernels, of which eight are the products it is there for. The rest are steps of
things that are one step: the RMSNorm (to float32, square, mean, rsqrt, times, back to bfloat16, times the weight; four
a layer), the rotary embedding (slices, minus, cat, times, times, plus, for queries and keys) and SwiGLU's gate (silu,
times). Each reads and writes the tokens' whole width in memory again, and each is launched by the host: of a prefill
of four prompts of 206 tokens, 221 ms on an RTX 3060, they were 40, and the host's launches of one prompt's 28 layers
took longer than the card's work (prefill-prof, 2026-11-25). Here each is one kernel: ``rms``, ``head`` (a head's norm
and its rotation, which also puts the heads before the places as the attention wants them) and ``gate``, which do the
same roundings in the same order: the numbers are those of transformers' but for the order the squares are summed in
(kern-probe: none of the norms' and gates' and two in a million of the heads' bfloat16 numbers differ). Qwen3-ASR
1.7B's layers over 4 x 206 tokens: 179 -> 168 ms, 8 x 206: 349 -> 310; Rumble-2-Flash's 87 -> 65 and, over a single
prompt, 29 -> 14.5.

The source is compiled once per process (0.15 s, beside the load of the model) by the NVRTC that PyTorch brings, for
the card there is, and launched through the driver's ``cuLaunchKernel`` on the stream that is current (so also into a
graph being captured). Installed only for the transformers file this was read against (its sha256: transformers
5.22.2); anything else, AUDIOANALIZER_QWEN3_KERNELS=0, or a step that fails leaves transformers' own. ``enabled``
(module-level) switches them off at run time, for measuring."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import os
import sys
import threading
from pathlib import Path
from typing import Any

ENV = "AUDIOANALIZER_QWEN3_KERNELS"  # "0": not installed
# sha256 of transformers/models/qwen3/modeling_qwen3.py as read for this (transformers 5.22.2)
KNOWN_FILES = frozenset({"63a6213c15d6fb04e58a1c64fd05a4cdfb49476443fbeef524f0e0486043824b"})

SOURCE = r"""
typedef unsigned short bf;  // a bfloat16: the upper half of a float
__device__ __forceinline__ float up(bf v) {
  union { unsigned int u; float f; } c;
  c.u = ((unsigned int)v) << 16;
  return c.f;
}
__device__ __forceinline__ bf down(float f) {  // to the nearest, ties to even, as PyTorch does
  union { float f; unsigned int u; } c;
  c.f = f;
  if (f != f) return 0x7FC0;
  return (bf)((c.u + (((c.u >> 16) & 1u) + 0x7FFFu)) >> 16);
}
// the sum of what the block's T threads have each
template <int T> __device__ __forceinline__ float total(float own, float* s, int t) {
  s[t] = own;
  for (int step = T / 2; step > 0; step >>= 1) {
    __syncthreads();
    if (t < step) s[t] += s[t + step];
  }
  __syncthreads();
  return s[0];
}
// a row of n numbers (n / 256 of them in each of the block's threads): its RMSNorm with the weight w
extern "C" __global__ void rms(const bf* x, const bf* w, bf* out, int n, double eps) {
  __shared__ float s[256];
  const int t = threadIdx.x, each = n / 256;
  const bf* row = x + (size_t)blockIdx.x * n;
  bf* to = out + (size_t)blockIdx.x * n;
  float own = 0.f;
  for (int k = 0; k < each; ++k) {
    const float v = up(row[t * each + k]);
    own += v * v;
  }
  const float scale = rsqrtf(total<256>(own, s, t) / n + (float)eps);
  for (int k = 0; k < each; ++k) {
    const int i = t * each + k;
    to[i] = down(up(w[i]) * up(down(up(row[i]) * scale)));
  }
}
// x [b, len, heads, d] -> out [b, heads, len, d]: a head's RMSNorm, then the rotary embedding of its place
// (cs and sn [cb, len, d], cb = b or 1); d = the block's 128 threads
extern "C" __global__ void head(const bf* x, const bf* w, const bf* cs, const bf* sn, bf* out, int len, int heads,
                                int d, int cb, double eps) {
  __shared__ float s[128];
  __shared__ float y[128];
  const int t = threadIdx.x;
  const int h = blockIdx.x % heads, p = (blockIdx.x / heads) % len, r = blockIdx.x / heads / len;
  const bf* row = x + (size_t)blockIdx.x * d;
  const float v = up(row[t]);
  const float scale = rsqrtf(total<128>(v * v, s, t) / d + (float)eps);
  y[t] = up(down(up(w[t]) * up(down(v * scale))));
  __syncthreads();
  const size_t at = ((size_t)(cb == 1 ? 0 : r) * len + p) * d + t;
  const float turned = t < d / 2 ? -y[t + d / 2] : y[t - d / 2];
  bf* to = out + ((size_t)(r * heads + h) * len + p) * d;
  to[t] = down(up(down(y[t] * up(cs[at]))) + up(down(turned * up(sn[at]))));
}
// a = silu(a) * b
extern "C" __global__ void gate(bf* a, const bf* b, long long n) {
  const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  for (int k = 0; k < 4; ++k)
    if (i + k < n) {
      const float v = up(a[i + k]);
      a[i + k] = down(up(down(v / (1.f + expf(-v)))) * up(b[i + k]));
    }
}
"""
KERNELS = ("rms", "head", "gate")

enabled = True
_LOCK = threading.Lock()
_installed: bool | None = None  # None: not tried yet
_building: threading.Thread | None = None
_cuda: Any = None  # the driver's library
_functions: dict[str, Any] = {}  # the kernels, once built
_plain: dict[str, Any] = {}  # transformers' own forwards


def install() -> bool:
    """Put the kernels into transformers' Qwen3 layers once per process and start to build them; True when they are
    in. False, and nothing changed, without a card, without transformers' Qwen3, for another version of its file, or
    with AUDIOANALIZER_QWEN3_KERNELS=0."""
    global _installed, _building
    with _LOCK:
        if _installed is not None:
            return _installed
        _installed = False
        if os.environ.get(ENV, "1").strip() == "0":
            return False
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            Q3 = importlib.import_module("transformers.models.qwen3.modeling_qwen3")
            digest = hashlib.sha256(Path(Q3.__file__).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001 - no such module or file: transformers' own path
            return False
        if digest not in KNOWN_FILES:
            return False
        _patch(Q3)
        torch.cuda.init()
        _building = threading.Thread(target=_build, name="qwen3-kernels", daemon=True)
        _building.start()
        _installed = True
        return True


def _patch(Q3: Any) -> None:
    """transformers' Qwen3 modules with these forwards, which are their own where a kernel does not apply."""
    _plain.update(rms=Q3.Qwen3RMSNorm.forward, attention=Q3.Qwen3Attention.forward, mlp=Q3.Qwen3MLP.forward)

    def rms(self, hidden_states):
        n = hidden_states.shape[-1]
        if n % 256 or not _ready(hidden_states) or not _ready(self.weight):
            return _plain["rms"](self, hidden_states)
        import torch

        out = torch.empty_like(hidden_states)
        _launch("rms", hidden_states.numel() // n, 256, hidden_states, self.weight, out, n,
                float(self.variance_epsilon))
        return out

    def attention(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        cos, sin = position_embeddings
        if (self.head_dim != 128 or not _ready(hidden_states) or not _ready(self.q_norm.weight)
                or cos.dtype != hidden_states.dtype):
            return _plain["attention"](self, hidden_states, position_embeddings, attention_mask,
                                       past_key_values=past_key_values, **kwargs)
        shape = hidden_states.shape[:-1]
        heads = (*shape, -1, self.head_dim)
        cos, sin = cos.contiguous(), sin.contiguous()
        query = _heads(self.q_norm, self.q_proj(hidden_states).view(heads), cos, sin)
        key = _heads(self.k_norm, self.k_proj(hidden_states).view(heads), cos, sin)
        value = self.v_proj(hidden_states).view(heads).transpose(1, 2)
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, self.layer_idx)
        interface = Q3.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, Q3.eager_attention_forward)
        out, weights = interface(
            self, query, key, value, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling,
            sliding_window=self.sliding_window, **kwargs)
        return self.o_proj(out.reshape(*shape, -1).contiguous()), weights

    def mlp(self, x):
        if not _ready(x) or type(self.act_fn).__name__ not in _SILU:
            return _plain["mlp"](self, x)
        a, b = self.gate_proj(x), self.up_proj(x)
        n = a.numel()
        _launch("gate", -(-n // 1024), 256, a, b, ctypes.c_longlong(n))
        return self.down_proj(a)

    Q3.Qwen3RMSNorm.forward, Q3.Qwen3Attention.forward, Q3.Qwen3MLP.forward = rms, attention, mlp


_SILU = frozenset({"SiLU", "SiLUActivation"})


def _heads(norm: Any, x: Any, cos: Any, sin: Any) -> Any:
    """The heads `x` [batch, places, heads, 128] normed and rotated, as [batch, heads, places, 128]."""
    import torch

    b, places, heads, d = x.shape
    out = torch.empty((b, heads, places, d), dtype=x.dtype, device=x.device)
    _launch("head", b * places * heads, d, x, norm.weight, cos, sin, out, places, heads, d, int(cos.shape[0]),
            float(norm.variance_epsilon))
    return out


def _ready(x: Any) -> bool:
    """Whether a kernel may take the tensor `x`: a bfloat16 one on the card, without gaps, nothing learnt from it."""
    import torch

    if not (enabled and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and not torch.is_grad_enabled()):
        return False
    if not _functions:
        if _building is not None:
            _building.join()
        if not _functions:  # not to be had on this machine
            return False
    return True


def _launch(name: str, grid: int, block: int, *args: Any) -> None:
    """The kernel `name` over `grid` blocks of `block` threads, on the stream that is current."""
    import torch

    values = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) if isinstance(a, int)
              else ctypes.c_double(a) if isinstance(a, float) else a for a in args]
    where = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
    _check(_cuda.cuLaunchKernel(_functions[name], grid, 1, 1, block, 1, 1, 0,
                                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), where, None))


def _check(code: int) -> None:
    if code:
        raise RuntimeError(f"CUDA driver error {code}")


def _build() -> None:
    """Compile and load the kernels; without them on any failure."""
    global _cuda
    try:
        import torch

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        binary = _compile(SOURCE, f"{props.major}{props.minor}")
        cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        with torch.cuda.stream(torch.cuda.current_stream()):  # the card's context is this thread's
            torch.cuda.current_stream().query()
            module = ctypes.c_void_p()
            _check(cuda.cuModuleLoadData(ctypes.byref(module), binary))
        found = {}
        for name in KERNELS:
            found[name] = ctypes.c_void_p()
            _check(cuda.cuModuleGetFunction(ctypes.byref(found[name]), module, name.encode()))
        _cuda = cuda
        _functions.update(found)
    except Exception:  # noqa: BLE001 - transformers' own steps then
        _functions.clear()


def _compile(source: str, arch: str) -> bytes:
    """`source` compiled for the architecture `arch` ("86") by the NVRTC of PyTorch's CUDA."""
    import torch

    major = torch.version.cuda.split(".")[0]
    names = ([str(Path(torch.__file__).parent / "lib" / f"nvrtc64_{major}0_0.dll")] if sys.platform == "win32"
             else [f"libnvrtc.so.{major}", "libnvrtc.so"])
    rtc = None
    for name in names:
        try:
            rtc = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if rtc is None:
        raise RuntimeError("no NVRTC")
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    _check(rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"qwen3.cu", 0, None, None))
    try:
        options = [f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17"]
        _check(rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)))
        _check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        _check(rtc.nvrtcGetCUBIN(program, binary))
        return binary.raw
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
