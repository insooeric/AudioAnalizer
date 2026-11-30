"""The one CUDA graph memory pool per device that every graph the pipeline captures goes into: the
decoding steps of stt_models (Whisper, Granite, Qwen3-ASR) and Parakeet's loop (2026-11-23). Language
ID's graphs were here too (2026-11-20 to 2026-11-24, ecapa.py).

The rule for a graph in this pool: it never runs at the same time as another one, and it keeps nothing
in the pool between replays (its inputs and outputs are buffers made before its capture), so any graph
may reuse what another one left there."""

from __future__ import annotations

_POOLS: dict = {}  # CUDA device index -> (pool handle, keeper graph, its tensor)
_SIDES: dict = {}  # CUDA device index -> the stream ``side_stream`` gives


def side_stream(torch, device):
    """The stream on `device` that a decoding step is warmed up on before its capture, one for all of them
    (2026-11-24). With a new stream for every capture, cuBLAS kept a workspace of 8 MB for each (on 23 streams
    187 MB, drafts-many2), and the allocator the blocks a warm-up had freed, which serve only their own stream."""
    dev = torch.device(device)
    index = torch.cuda.current_device() if dev.index is None else dev.index
    if index not in _SIDES:
        _SIDES[index] = torch.cuda.Stream(device=torch.device("cuda", index))
    return _SIDES[index]


def graph_pool(torch, device):
    """The one memory pool every captured graph on `device` goes into (2026-11-16).
    With torch's default, a pool per graph, a graph freed after a later graph's capture and
    then empty_cache left the later graph reading freed memory: an illegal memory access on
    its next replay (Qwen3-ASR's grown batched step in opt-wgraph; the same on toy steps of
    plain torch in opt-gfree-toy, torch 2.14). A freed graph's blocks now go back to the
    shared pool, which a tiny graph captured into it first keeps in use for the process, so
    torch never releases it. The graphs never run at once and keep nothing in the pool between
    replays (their outputs go to buffers made before the capture), so sharing is safe.

    The keeper's capture is thread-local (2026-11-20): one thread can make the pool while
    another calls CUDA (the diarization prefetch, the first-pass model's load), which a global
    capture would refuse."""
    dev = torch.device(device)
    if dev.index is None:  # "cuda" and "cuda:0" are one device, so one pool
        dev = torch.device("cuda", torch.cuda.current_device())
    key = dev.index
    if key not in _POOLS:
        pool = torch.cuda.graph_pool_handle()
        x = torch.zeros(1, device=dev)
        keeper = torch.cuda.CUDAGraph()
        with torch.cuda.graph(keeper, pool=pool, capture_error_mode="thread_local"):
            x.add_(1)
        _POOLS[key] = (pool, keeper, x)
    return _POOLS[key][0]
