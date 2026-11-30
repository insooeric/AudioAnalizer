"""Silero VAD's 16 kHz model (silero-vad 6.x, its TorchScript ``silero_vad.jit``) over many windows at
once: every 512-sample window's speech probability, as the model's own ``audio_forward(wav,
16000)`` gives it (to within 1e-4), several times as fast.

Per window the model runs: the window joined to the 64 samples before it (zeros at the start),
a reflect pad of 64, the STFT as a strided convolution, the magnitude, four convolution + ReLU
blocks, one LSTM cell step (the only state carried from window to window), ReLU, a 1 x 1
convolution and a sigmoid. Here

- everything up to the LSTM is a matrix product a layer over a block of windows: the STFT's four
  frames a window against its basis, and each convolution's frames joined to their neighbours
  against its kernel (a window has four frames, then two, then one, so that the last two
  convolutions see one place and the zeros around it);
- the LSTM takes a block's windows as one sequence (``torch.lstm``: oneDNN's where there is one).

Until 2026-11-24 every step was the kernel the model's own one-window calls take (a convolution a
window, an LSTM cell step a window), for the same values bit for bit. That no longer holds: the
products add up in another order. front-time (MSI, 2026-11-24), six
meetings of 5 to 100 minutes against the old form: the largest difference of a probability 5.0e-5 in 520,000
windows, none on the other side of a threshold, the regions the same; EN2002a (35 minutes) 3.95 ->
0.86 s, ICSI Bns001 (100 minutes) 10.5 -> 2.3 s.

The stateless part of each block runs on up to ``dsp.cpu_threads()`` worker threads, a
contiguous slice of at least MIN_ROWS windows each, and the next blocks' are queued while the
LSTM runs over this one (torch's intra-op threads stay at silero's 1 in every thread). The work
is in torch's kernels, which leave Python's GIL to other threads.

``batched(model)`` checks the model once against its own ``audio_forward`` on a fixed signal
and gives None (the caller keeps the model's own path) when the network is not this one or
the values differ by more than CLOSE. The network's computation is Silero VAD's (silero-vad, MIT,
Silero Team, <https://github.com/snakers4/silero-vad>); see NOTICE.md."""

import concurrent.futures as cf
import threading
import weakref
from collections import deque

import numpy as np
import torch

FRAME, CONTEXT, PAD = 512, 64, 64  # 16 kHz: window, samples carried from the window before, STFT pad
BLOCK = 512  # windows a block: 16.4 s of audio, about 10 MB of intermediates
MIN_ROWS = 64  # windows a worker's slice holds at least
AHEAD = 2  # blocks whose stateless part is queued beside the LSTM
CLOSE = 1e-4  # the largest difference from the model's own probabilities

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
# The encoder's convolutions (kernel 3, padding 1, strides 1, 2, 2, 1) over a window's frames, four of them, then
# four, two, one: the frames each output sees (-1: padding), and the kernel's taps they go through.
_SEES = (((-1, 0, 1), (0, 1, 2), (1, 2, 3), (2, 3, -1)), ((-1, 0, 1), (1, 2, 3)), ((-1, 0, 1),), ((-1, 0, -1),))
_CHECK_SEC = 2.0

_BATCHED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()  # model -> SileroBatch or None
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
        self._basis = found["stft.forward_basis_buffer"][:, 0].T.contiguous()  # (256, 258)
        self._enc = []
        for i, sees in enumerate(_SEES):
            w = found[f"encoder.{i}.reparam_conv.weight"].detach()  # (out, in, taps)
            taps = [k for k in range(3) if any(row[k] >= 0 for row in sees)]  # those that see a frame
            w = w[:, :, taps].permute(2, 1, 0).reshape(-1, w.shape[0]).contiguous()  # (taps * in, out)
            at = torch.tensor([[row[k] for k in taps] for row in sees])
            self._enc.append((w, found[f"encoder.{i}.reparam_conv.bias"].detach(), at))
        self._lstm = [found[f"decoder.rnn.{k}"].detach()
                      for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
        self._dec_w = found["decoder.decoder.2.weight"].detach().view(1, 128)
        self._dec_b = found["decoder.decoder.2.bias"].detach()

    def probs(self, wav: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
        """Every window's speech probability, float32 [ceil(len(wav) / 512)] (the last window
        zero-padded), for 16 kHz float32 samples on the CPU."""
        with torch.inference_mode():  # as in the workers (a thread does not inherit the mode)
            return self._probs(wav, block)

    def _probs(self, wav: torch.Tensor, block: int) -> torch.Tensor:
        n = -(-wav.shape[0] // FRAME)
        if not n:
            return torch.zeros(0)
        padded = torch.zeros(CONTEXT + n * FRAME)
        padded[CONTEXT:CONTEXT + wav.shape[0]] = wav
        frames = padded.unfold(0, CONTEXT + FRAME, FRAME)  # [n, 576]: samples before + window
        pool, workers = _pool()
        h = c = torch.zeros(1, 1, 128)
        out = []
        queued: deque = deque()
        for a in range(0, n, block):
            while len(queued) <= AHEAD and (b := a + len(queued) * block) < n:
                queued.append(self._queue(frames[b:b + block], pool, workers))
            parts = [p.result() if isinstance(p, cf.Future) else self._front(p) for p in queued.popleft()]
            e = torch.cat(parts) if len(parts) > 1 else parts[0]
            hs, h, c = torch.lstm(e[:, None], (h, c), self._lstm, True, 1, 0.0, False, False, False)
            out.append(torch.sigmoid(torch.nn.functional.linear(torch.relu(hs[:, 0]), self._dec_w, self._dec_b))[:, 0])
        return torch.cat(out)

    def _queue(self, frames: torch.Tensor, pool, workers: int) -> list:
        """The block's front: futures of contiguous slices on the pool, or the block itself
        (run here when taken) without one."""
        if pool is None:
            return [frames]
        m = frames.shape[0]
        step = -(-m // max(1, min(workers, m // MIN_ROWS)))
        return [pool.submit(self._front, frames[i:i + step]) for i in range(0, m, step)]

    def _front(self, frames: torch.Tensor) -> torch.Tensor:
        """Windows [m, 576] -> the encoder's output [m, 128]: reflect pad, the STFT of four frames,
        the magnitude, four convolution + ReLU blocks."""
        with torch.inference_mode():
            m = frames.shape[0]
            x = torch.nn.functional.pad(frames, (0, PAD), mode="reflect")
            ft = x.unfold(1, 256, 128).reshape(-1, 256) @ self._basis
            real, imag = ft[:, :129], ft[:, 129:]
            y = torch.sqrt(real.square() + imag.square()).view(m, -1, 129)
            for w, b, at in self._enc:
                y = torch.cat([y, y.new_zeros(m, 1, y.shape[2])], 1)  # at -1: the padding
                y = torch.addmm(b, y[:, at.flatten()].reshape(-1, w.shape[0]), w).relu_().view(m, len(at), -1)
            return y[:, 0]


def batched(model) -> "SileroBatch | None":
    """The batched form of `model` when it gives the model's own ``audio_forward`` values on a
    fixed signal (checked once per model, to CLOSE), else None."""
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
            own = model.audio_forward(wav, 16000).squeeze(0)
            got = candidate.probs(wav)
            if got.shape == own.shape and bool((got - own).abs().max() <= CLOSE):
                found = candidate
    except Exception:  # noqa: BLE001 - any other network, op or version: the model's own path
        found = None
    _BATCHED[model] = found
    return found
