"""Silero VAD's 16 kHz model (silero-vad 6.x, its TorchScript ``silero_vad.jit``) with the part
that carries no state run on many windows at once: every 512-sample window's speech
probability, the same values bit for bit as the model's own ``audio_forward(wav, 16000)``,
2.2 times as fast (opt-vad-batch, 2026-11-17: 257,832 windows of five AMI meetings, the quick
meeting and four mixes, and 200 random stretches, 0 differing; 0.284 -> 0.131 ms a window).

Per window the model runs: the window joined to the 64 samples before it (zeros at the start),
a reflect pad of 64, the STFT as a strided convolution, the magnitude, four convolution + ReLU
blocks, one LSTM cell step (the only state carried from window to window), ReLU, a 1 x 1
convolution and a sigmoid. Here everything but the LSTM cell runs on a block of windows:

- the convolutions through the kernel the one-window calls take (PyTorch's slow
  im2col + GEMM convolution, ``aten::thnn_conv2d``, which works window by window inside a
  batch with the same matrix shapes; oneDNN, which PyTorch picks for batches, is not used);
- the magnitude, the ReLUs and the decoder's input as elementwise ops whose values do not
  depend on the batch (squares, sums, square roots, max);
- the sigmoid on a strided view, so every element takes the scalar path a one-element tensor
  takes (the vectorized exp can differ in the last bit).

The LSTM cell steps window by window inside TorchScript (``torch.lstm_cell``, as the model's
own cell calls it), which also leaves Python's GIL to other threads, as ``audio_forward`` does.

The stateless part of each block runs on up to ``dsp.cpu_threads()`` worker threads, a
contiguous slice of at least MIN_ROWS windows each, and the next block's is queued while the
LSTM steps through this one: the kernels work window by window, so a slice gives the values
the whole block gives (torch's intra-op threads stay at silero's 1 in every thread).
opt-vad-par2, 2026-11-17: the quick meeting and four mixes 3.70 s (one thread, 2048-window
blocks) -> 1.31 s (4 workers, 512-window blocks; 2048: 1.51 s); five AMI meetings, the
meeting and the mixes, 257,832 windows, 11.6 s against audio_forward's 73.2 s, 0 differing,
and 200 random stretches 0 differing; beside a thread that keeps Python busy 0.86 s against
one thread's 1.53 s, that thread's own time the same.

``batched(model)`` checks the model once against its own ``audio_forward`` on a fixed signal
and gives None (the caller keeps the model's own path) when the network is not this one or
the values differ. No ``from __future__ import annotations`` here: TorchScript compiles
``_steps``. The network's computation is Silero VAD's (silero-vad, MIT,
Silero Team, <https://github.com/snakers4/silero-vad>); see NOTICE.md."""

import concurrent.futures as cf
import threading
import weakref

import numpy as np
import torch

FRAME, CONTEXT, PAD = 512, 64, 64  # 16 kHz: window, samples carried from the window before, STFT pad
BLOCK = 512  # windows a block: 16.4 s of audio, about 10 MB of intermediates
MIN_ROWS = 64  # windows a worker's slice holds at least

# Silero VAD 6's 16 kHz network: every parameter and buffer, by name and shape
_SHAPES = {
    "stft.forward_basis_buffer": (258, 1, 256),
    "encoder.0.reparam_conv.weight": (128, 129, 3), "encoder.0.reparam_conv.bias": (128,),
    "encoder.1.reparam_conv.weight": (64, 128, 3), "encoder.1.reparam_conv.bias": (64,),
    "encoder.2.reparam_conv.weight": (64, 64, 3), "encoder.2.reparam_conv.bias": (64,),
    "encoder.3.reparam_conv.weight": (128, 64, 3), "encoder.3.reparam_conv.bias": (128,),
    "decoder.rnn.weight_ih": (512, 128), "decoder.rnn.weight_hh": (512, 128),
    "decoder.rnn.bias_ih": (512,), "decoder.rnn.bias_hh": (512,),
    "decoder.decoder.2.weight": (1, 128, 1), "decoder.decoder.2.bias": (1,),
}
_STRIDES = (1, 2, 2, 1)  # the encoder blocks' (kernel 3, padding 1)
_CHECK_SEC = 2.0

_BATCHED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()  # model -> SileroBatch or None
_STEPS = None
_POOLS: "dict[int, cf.ThreadPoolExecutor]" = {}  # worker count -> its pool, for the process
_POOLS_LOCK = threading.Lock()


def _pool():
    """(the worker pool, its size) for ``dsp.cpu_threads()`` workers; (None, 1) for one."""
    from audioanalizer import dsp

    n = dsp.cpu_threads()
    if n <= 1:
        return None, 1
    with _POOLS_LOCK:
        pool = _POOLS.get(n)
        if pool is None:
            pool = _POOLS[n] = cf.ThreadPoolExecutor(n, thread_name_prefix="silero")
    return pool, n


def _steps(e, h, c, w_ih, w_hh, b_ih, b_hh):
    # unannotated: tensors to TorchScript, as the empty list's items are
    hs = []
    for t in range(e.size(0)):
        h, c = torch.lstm_cell(e[t:t + 1], [h, c], w_ih, w_hh, b_ih, b_hh)
        hs.append(h)
    return torch.cat(hs), h, c


def _scripted_steps():
    global _STEPS
    if _STEPS is None:
        _STEPS = torch.jit.script(_steps)
    return _STEPS


class SileroBatch:
    """The weights of a loaded silero model (``silero_vad.load_silero_vad()``); ValueError when
    its 16 kHz network is not silero-vad 6's."""

    def __init__(self, model) -> None:
        net = getattr(model, "_model", None)
        if net is None:
            raise ValueError("no 16 kHz network")
        found = dict(net.named_parameters())
        found.update(dict(net.named_buffers()))
        if {k: tuple(v.shape) for k, v in found.items()} != _SHAPES:
            raise ValueError("not silero-vad 6's 16 kHz network")
        if any(v.dtype != torch.float32 or v.device.type != "cpu" for v in found.values()):
            raise ValueError("not float32 on the CPU")
        self._basis = found["stft.forward_basis_buffer"].unsqueeze(2).contiguous()
        self._enc = [(found[f"encoder.{i}.reparam_conv.weight"].unsqueeze(2).contiguous(),
                      found[f"encoder.{i}.reparam_conv.bias"]) for i in range(4)]
        self._lstm = tuple(found[f"decoder.rnn.{k}"]
                           for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
        self._dec_w = found["decoder.decoder.2.weight"].unsqueeze(2).contiguous()
        self._dec_b = found["decoder.decoder.2.bias"]
        self._steps = _scripted_steps()

    def probs(self, wav: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
        """Every window's speech probability, float32 [ceil(len(wav) / 512)] (the last window
        zero-padded), for 16 kHz float32 samples on the CPU."""
        with torch.inference_mode():  # as in the workers (a thread does not inherit the mode)
            return self._probs(wav, block)

    def _probs(self, wav: torch.Tensor, block: int) -> torch.Tensor:
        n = -(-wav.shape[0] // FRAME)
        padded = torch.zeros(CONTEXT + n * FRAME)
        padded[CONTEXT:CONTEXT + wav.shape[0]] = wav
        frames = padded.unfold(0, CONTEXT + FRAME, FRAME)  # [n, 576]: samples before + window
        pool, workers = _pool()
        h = torch.zeros(1, 128)
        c = torch.zeros(1, 128)
        out = []
        pending = self._queue(frames[:block], pool, workers) if n else []
        for a in range(0, n, block):
            parts = [p.result() if isinstance(p, cf.Future) else self._front(p) for p in pending]
            e = torch.cat(parts) if len(parts) > 1 else parts[0]
            if a + block < n:  # the next block's front on the workers while the LSTM runs
                pending = self._queue(frames[a + block:a + 2 * block], pool, workers)
            hs, h, c = self._steps(e, h, c, *self._lstm)
            out.append(self._decode(hs))
        return torch.cat(out) if out else torch.zeros(0)

    def _queue(self, frames: torch.Tensor, pool, workers: int) -> list:
        """The block's front: futures of contiguous slices on the pool, or the block itself
        (run here when taken) without one."""
        if pool is None:
            return [frames]
        m = frames.shape[0]
        step = -(-m // max(1, min(workers, m // MIN_ROWS)))
        return [pool.submit(self._front, frames[i:i + step]) for i in range(0, m, step)]

    def _front(self, frames: torch.Tensor) -> torch.Tensor:
        """Windows [m, 576] -> the encoder's output [m, 128]: reflect pad, the STFT as a
        strided convolution, the magnitude, four convolution + ReLU blocks."""
        conv = torch.ops.aten.thnn_conv2d
        with torch.inference_mode():
            x = torch.nn.functional.pad(frames, (0, PAD), mode="reflect")
            ft = conv(x[:, None, None, :], self._basis, [1, 256], None, [1, 128], [0, 0])[:, :, 0, :]
            real, imag = ft[:, :129], ft[:, 129:]
            y = torch.sqrt(real ** 2 + imag ** 2)[:, :, None, :]
            for (w, b), s in zip(self._enc, _STRIDES):
                y = torch.relu(conv(y, w, [1, 3], b, [1, s], [0, 1]))
            return y[:, :, 0, 0]

    def _decode(self, hs: torch.Tensor) -> torch.Tensor:
        """The LSTM's outputs [m, 128] -> the probabilities [m]: ReLU, the 1 x 1 convolution,
        the sigmoid on a strided view (every element on the scalar path)."""
        m = hs.shape[0]
        z = torch.ops.aten.thnn_conv2d(torch.relu(hs)[:, :, None, None], self._dec_w, [1, 1],
                                       self._dec_b, [1, 1], [0, 0])
        spread = torch.empty(m, 2)  # every other element: the sigmoid's scalar path
        spread[:, 0] = z.reshape(m)
        return torch.sigmoid(spread[:, :1]).reshape(m)


def batched(model) -> "SileroBatch | None":
    """The batched form of `model` when it gives the model's own ``audio_forward`` values on a
    fixed signal (checked once per model), else None."""
    if not hasattr(torch, "ops"):  # a stand-in torch
        return None
    try:
        return _BATCHED[model]
    except KeyError:
        pass
    except TypeError:  # not weak-referenceable: no batched form
        return None
    found = None
    try:
        candidate = SileroBatch(model)
        rng = np.random.default_rng(0)
        t = np.arange(int(_CHECK_SEC * 16000)) / 16000
        sig = (0.1 * rng.standard_normal(t.size) + 0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        sig[: sig.size // 4] *= 0.01  # a quiet start, then speech-like energy
        wav = torch.from_numpy(sig)
        with torch.inference_mode():
            if torch.equal(candidate.probs(wav), model.audio_forward(wav, 16000).squeeze(0)):
                found = candidate
    except Exception:  # noqa: BLE001 - any other network, op or version: the model's own path
        found = None
    _BATCHED[model] = found
    return found
