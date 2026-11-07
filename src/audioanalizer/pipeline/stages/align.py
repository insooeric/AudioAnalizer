"""Attach a speaker to every STT segment/word using the diarization timeline."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context


class Align:
    name = "align"
    requires = ("stt_segments", "diar_segments")
    provides = ("aligned",)

    def __call__(self, ctx: Context) -> None:
        # Word-level majority vote: each word takes the speaker whose diar segment
        # overlaps it most; a segment takes the majority of its words and is split
        # if speakers change mid-segment.
        # TODO: implement split; for now assign by segment midpoint.
        for seg in ctx.stt_segments:
            mid = (seg.start_sec + seg.end_sec) / 2
            seg.speaker_id = _speaker_at(ctx, mid)


def _speaker_at(ctx: Context, t: float) -> str | None:
    best, best_len = None, -1.0
    for d in ctx.diar_segments:
        if d.start_sec <= t <= d.end_sec:
            length = d.end_sec - d.start_sec
            if length > best_len:
                best, best_len = d.speaker_id, length
    return best
