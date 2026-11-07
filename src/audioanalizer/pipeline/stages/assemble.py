"""Turn a filled Context into the AnalysisOutput contract."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


def build_output(ctx: Context, analysis: S.AnalysisInfo) -> S.AnalysisOutput:
    assert ctx.input_info is not None, "ingest did not run"

    speakers = [_speaker(ctx, spk) for spk in ctx.speaker_ids]
    transcript = _transcript(ctx)
    timeline = _timeline(ctx) if ctx.config.include_timeline else S.Timeline()

    return S.AnalysisOutput(
        analysis=analysis,
        input=ctx.input_info,
        audio_quality=ctx.audio_quality or S.AudioQuality(),
        language=ctx.language or _unknown_language(),
        conversation=ctx.conversation or _empty_conversation(ctx),
        main_speaker_candidates=ctx.main_speaker_candidates,
        speakers=speakers,
        transcript=transcript,
        timeline=timeline,
    )


def _speaker(ctx: Context, spk: str) -> S.Speaker:
    segs = sorted((d for d in ctx.diar_segments if d.speaker_id == spk), key=lambda d: d.start_sec)
    durs = [d.end_sec - d.start_sec for d in segs]
    total = sum(durs)
    dur_all = ctx.duration_sec or 1.0
    return S.Speaker(
        id=spk,
        total_speech_sec=round(total, 3),
        speech_share=round(total / dur_all, 4),
        turn_count=len(segs),
        mean_turn_sec=round(total / len(segs), 3) if segs else 0.0,
        longest_turn_sec=round(max(durs), 3) if durs else 0.0,
        first_speech_sec=segs[0].start_sec if segs else 0.0,
        last_speech_sec=segs[-1].end_sec if segs else 0.0,
        active_segments=[S.TimeSpan(start_sec=d.start_sec, end_sec=d.end_sec) for d in segs],
        language=ctx.speaker_language.get(spk)
        or S.SpeakerLanguage(primary="und", distribution={}),
        accent=ctx.accent_by_speaker.get(spk) or S.Accent(language="und", note="not computed"),
        voice=ctx.voice_by_speaker.get(spk) or S.Voice(),
        delivery=ctx.delivery_by_speaker.get(spk) or _empty_delivery(ctx),
        interaction=ctx.interaction_by_speaker.get(spk) or _empty_interaction(),
        content=ctx.content_by_speaker.get(spk) or _empty_content(),
        affect=ctx.affect_by_speaker.get(spk) or S.Affect(),
    )


def _transcript(ctx: Context) -> S.Transcript:
    segments = []
    for i, s in enumerate(ctx.stt_segments):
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
                words=[
                    S.Word(text=w.text, start_sec=w.start_sec, end_sec=w.end_sec, confidence=w.confidence)
                    for w in s.words
                ]
                if ctx.config.include_words
                else [],
            )
        )
    return S.Transcript(full_text=" ".join(s.text for s in ctx.stt_segments), segments=segments)


def _timeline(ctx: Context) -> S.Timeline:
    res = ctx.config.thresholds.timeline_resolution_sec
    n = int(ctx.duration_sec // res) + 1
    frames = []
    for i in range(n):
        t = i * res
        active = sorted({d.speaker_id for d in ctx.diar_segments if d.start_sec <= t < d.end_sec})
        frames.append(S.ActivityFrame(t_sec=t, active=active))
    return S.Timeline(
        resolution_sec=res,
        speaker_activity=frames,
        loudness_lufs_short_term=ctx.loudness_short_term,
        f0_hz_by_speaker=ctx.f0_tracks,
    )


# ----------------------------------------------------------------- empties (stubs only)


def _unknown_language() -> S.LanguageInfo:
    return S.LanguageInfo(primary="und", primary_confidence=0.0, code_switching_detected=False, distribution={})


def _empty_conversation(ctx: Context) -> S.Conversation:
    ids = ctx.speaker_ids
    return S.Conversation(
        speaker_count=len(ids),
        speaker_count_confidence=ctx.speaker_count_confidence or 0.0,
        total_speech_sec=0.0, speech_ratio=0.0, silence_ratio=0.0,
        overlap_sec=0.0, overlap_ratio=0.0, turn_count=0, mean_turn_sec=0.0,
        response_latency=S.LatencyStats(mean_sec=0.0, median_sec=0.0, p90_sec=0.0),
        speech_share={i: 0.0 for i in ids}, gini_speech_share=0.0,
    )


def _empty_delivery(ctx: Context) -> S.Delivery:
    th = ctx.config.thresholds
    return S.Delivery(
        pauses=S.Pauses(count=0, per_minute=0.0, mean_sec=0.0, median_sec=0.0, max_sec=0.0,
                        long_pause_count=0, long_pause_threshold_sec=th.long_pause_sec, pause_time_ratio=0.0),
        fillers=S.Fillers(count=0, per_minute=0.0, ratio_of_words=0.0),
        disfluencies=S.Disfluencies(repetitions=0, false_starts=0, self_corrections=0, prolongations=0, total_per_minute=0.0),
        clarity=S.Clarity(mean_word_confidence=0.0, low_confidence_word_ratio=0.0, low_confidence_threshold=th.low_word_confidence),
    )


def _empty_interaction() -> S.Interaction:
    return S.Interaction(
        interruptions_made=0, interruptions_received=0, overlap_sec=0.0, overlap_ratio_of_own_speech=0.0,
        backchannels_given=0, backchannels_received=0, questions_asked=0, questions_received=0,
        yielded_turn_count=0, held_turn_through_overlap_count=0,
    )


def _empty_content() -> S.Content:
    return S.Content(word_count=0, unique_word_count=0, type_token_ratio=0.0)
