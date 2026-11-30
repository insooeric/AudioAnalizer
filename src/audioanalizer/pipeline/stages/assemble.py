"""Turn a filled Context into the AnalysisOutput contract.

Rule: anything a stage did not compute is None in the output, never a zero
placeholder. Speakers without a transcript get delivery=None and content=None.

Definitions:
  speakers[] turn stats  turn_count, mean_turn_sec and longest_turn_sec are over the
                         speaker's conversation turns (ctx.turns, interaction.build_turns:
                         diar runs merged across gaps nobody else takes; listener
                         contributions are not turns), the same turns behind
                         conversation.turn_count; mean / longest are None when the speaker
                         holds no turn, all three are None when no turns were built. first / last speech and active_segments are the
                         raw diar segments.
  timeline               n = ceil(duration / resolution_sec) bins, bin i covering
                         [i * res, (i + 1) * res) and labelled t_sec = i * res, the bins
                         of the loudness and f0 arrays. A speaker is active in a bin when
                         any of their diar segments overlaps it.
  fallbacks              a stage that did not run leaves None for what it computes. With
                         no interaction stage, the conversation block keeps what the
                         diarization gives directly (speech time, shares, Gini) and is None
                         for overlap, latency, interruptions and the turn stats (unless
                         ctx.turns was filled anyway); each
                         speaker's interaction block is all None. Without language ID the
                         language is "und" with no confidence.
"""

from __future__ import annotations

import math

from audioanalizer.pipeline.base import Context, union_spans
from audioanalizer.schema import output as S

# A diar segment that only touches a bin edge (within float noise) is not active in that bin.
_BIN_EDGE_TOLERANCE_SEC = 1e-9


def build_output(ctx: Context, analysis: S.AnalysisInfo) -> S.AnalysisOutput:
    assert ctx.input_info is not None, "ingest did not run"

    speakers = [_speaker(ctx, spk) for spk in ctx.speaker_ids]
    transcript = _transcript(ctx)
    timeline = (
        _timeline(ctx) if ctx.config.include_timeline
        else S.Timeline(resolution_sec=ctx.config.thresholds.timeline_resolution_sec)
    )

    return S.AnalysisOutput(
        analysis=analysis,
        input=ctx.input_info,
        audio_quality=ctx.audio_quality or S.AudioQuality(),
        language=ctx.language or _unknown_language(),
        language_support=ctx.language_support,
        conversation=ctx.conversation or _empty_conversation(ctx),
        main_speaker_candidates=ctx.main_speaker_candidates,
        speakers=speakers,
        transcript=transcript,
        timeline=timeline,
        audio_events=ctx.audio_events,
        emotion=ctx.emotion,
    )


def _speaker(ctx: Context, spk: str) -> S.Speaker:
    """One speaker of ctx.speaker_ids (so they have at least one diar segment)."""
    segs = sorted((d for d in ctx.diar_segments if d.speaker_id == spk), key=lambda d: d.start_sec)
    total = sum(d.end_sec - d.start_sec for d in segs)
    turn_durs = [t.duration_sec for t in ctx.turns if t.speaker_id == spk]
    return S.Speaker(
        id=spk,
        total_speech_sec=round(total, 3),
        speech_share=round(total / (ctx.duration_sec or 1.0), 4),
        turn_count=len(turn_durs) if _turns_built(ctx) else None,
        mean_turn_sec=round(sum(turn_durs) / len(turn_durs), 3) if turn_durs else None,
        longest_turn_sec=round(max(turn_durs), 3) if turn_durs else None,
        # diarization times are frame arithmetic (0.46 arrives as 0.45999999999999996)
        first_speech_sec=round(segs[0].start_sec, 3),
        last_speech_sec=round(max(d.end_sec for d in segs), 3),
        active_segments=[
            S.TimeSpan(start_sec=round(d.start_sec, 3), end_sec=round(d.end_sec, 3)) for d in segs
        ],
        language=ctx.speaker_language.get(spk)
        or S.SpeakerLanguage(primary="und", distribution={}),
        accent=ctx.accent_by_speaker.get(spk) or S.Accent(language="und", note="not computed"),
        voice=ctx.voice_by_speaker.get(spk) or S.Voice(),
        delivery=ctx.delivery_by_speaker.get(spk),
        interaction=ctx.interaction_by_speaker.get(spk) or _empty_interaction(),
        content=ctx.content_by_speaker.get(spk),
        affect=ctx.affect_by_speaker.get(spk) or S.Affect(),
        emotion=ctx.emotion_by_speaker.get(spk),
    )


def _transcript(ctx: Context) -> S.Transcript:
    segments = []
    for i, s in enumerate(ctx.stt_segments):
        flags = ctx.segment_flags.get(i, {})
        word_emotion = ctx.word_emotion.get(i) or []
        word_delivery = ctx.word_delivery.get(i) or []
        segments.append(
            S.Segment(
                id=i,
                speaker_id=s.speaker_id or "SPK_UNK",
                start_sec=s.start_sec,
                end_sec=s.end_sec,
                language=s.language,
                text=s.text,
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
                stt_model=s.model,
                is_backchannel=bool(flags.get("is_backchannel", False)),
                is_question=bool(flags.get("is_question", False)),
                overlaps_with=list(flags.get("overlaps_with", [])),
                emotion=ctx.segment_emotion.get(i),
                words=[
                    S.Word(
                        text=w.text, start_sec=w.start_sec, end_sec=w.end_sec,
                        confidence=w.confidence,
                        emotion=word_emotion[j] if j < len(word_emotion) else None,
                        delivery=word_delivery[j] if j < len(word_delivery) else None,
                    )
                    for j, w in enumerate(s.words)
                ]
                if ctx.config.include_words
                else [],
            )
        )
    return S.Transcript(full_text=" ".join(s.text for s in ctx.stt_segments), segments=segments)


def _timeline(ctx: Context) -> S.Timeline:
    res = ctx.config.thresholds.timeline_resolution_sec
    n_bins = math.ceil(ctx.duration_sec / res) if ctx.duration_sec > 0 else 0
    active: list[set[str]] = [set() for _ in range(n_bins)]
    for d in ctx.diar_segments:
        for i in _bins_overlapped(d.start_sec, d.end_sec, res, n_bins):
            active[i].add(d.speaker_id)
    return S.Timeline(
        resolution_sec=res,
        speaker_activity=[
            S.ActivityFrame(t_sec=round(i * res, 6), active=sorted(spks))
            for i, spks in enumerate(active)
        ],
        loudness_lufs_short_term=ctx.loudness_short_term,
        f0_hz_by_speaker=ctx.f0_tracks,
    )


def _bins_overlapped(start: float, end: float, res: float, n_bins: int) -> range:
    """Indices i < n_bins of the bins [i * res, (i + 1) * res) that [start, end) overlaps."""
    first = max(0, math.floor((start + _BIN_EDGE_TOLERANCE_SEC) / res))
    last = min(n_bins - 1, math.ceil((end - _BIN_EDGE_TOLERANCE_SEC) / res) - 1)
    return range(first, last + 1)


# ----------------------------------------------------------------- fallbacks


def _turns_built(ctx: Context) -> bool:
    """Whether ctx.turns holds the conversation turns: the interaction stage builds them
    together with ctx.conversation. An empty list with no conversation means not built."""
    return ctx.conversation is not None or bool(ctx.turns)


def _unknown_language() -> S.LanguageInfo:
    """Language ID did not run: undetermined, with no confidence."""
    return S.LanguageInfo(
        primary="und", primary_confidence=None, code_switching_detected=False, distribution={}
    )


def _empty_conversation(ctx: Context) -> S.Conversation:
    """The interaction stage did not run. Speech time, shares and their Gini come straight
    from the diarization (the same definitions as the interaction stage); everything that
    needs its turn and overlap analysis is None; the turn stats are those of ctx.turns when
    it was filled anyway, else None."""
    ids = ctx.speaker_ids
    dur = ctx.duration_sec or 1.0
    own_sec = {
        spk: sum(d.end_sec - d.start_sec for d in ctx.diar_segments if d.speaker_id == spk)
        for spk in ids
    }
    spans = union_spans([(d.start_sec, d.end_sec) for d in ctx.diar_segments])
    speech = sum(e - s for s, e in spans)
    turn_durs = [t.duration_sec for t in ctx.turns]
    confidence = ctx.speaker_count_confidence
    return S.Conversation(
        speaker_count=len(ids),
        speaker_count_confidence=round(confidence, 3) if confidence is not None else None,
        total_speech_sec=round(speech, 3),
        speech_ratio=round(speech / dur, 4),
        silence_ratio=round(max(0.0, 1.0 - speech / dur), 4),
        overlap_sec=None,
        overlap_ratio=None,
        turn_count=len(turn_durs) if turn_durs else None,
        mean_turn_sec=round(sum(turn_durs) / len(turn_durs), 3) if turn_durs else None,
        response_latency=S.LatencyStats(),
        interruption_matrix=None,
        speech_share={spk: round(sec / dur, 4) for spk, sec in own_sec.items()},
        gini_speech_share=round(_gini(list(own_sec.values())), 4),
    )


def _gini(values: list[float]) -> float:
    """Gini coefficient of the speakers' speech seconds: 0 for equal shares, towards 1 when
    one speaker holds all of it; 0.0 when nobody speaks (the interaction stage's formula)."""
    xs = sorted(values)
    n, total = len(xs), sum(xs)
    if n == 0 or total == 0:
        return 0.0
    return 2 * sum(rank * x for rank, x in enumerate(xs, start=1)) / (n * total) - (n + 1) / n


def _empty_interaction() -> S.Interaction:
    """The interaction stage did not run: none of the speaker's interaction was computed."""
    return S.Interaction(
        interruptions_made=None,
        interruptions_received=None,
        overlap_sec=None,
        overlap_ratio_of_own_speech=None,
        backchannels_given=None,
        backchannels_received=None,
        questions_asked=None,
        questions_received=None,
        yielded_turn_count=None,
        held_turn_through_overlap_count=None,
    )
