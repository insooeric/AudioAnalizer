"""Stage registry. Order matters; the runner validates requires/provides."""

from audioanalizer.pipeline.stages import (
    align,
    assemble,
    audio_quality,
    diarization,
    ingest,
    interaction,
    language_id,
    main_speaker,
    prosody,
    stt,
    text_metrics,
    vad,
)

DEFAULT_STAGES = (
    ingest.Ingest(),
    vad.Vad(),
    audio_quality.AudioQualityStage(),  # needs speech regions for SNR / noise floor
    diarization.Diarization(),
    language_id.LanguageId(),
    stt.Stt(),
    align.Align(),
    prosody.Prosody(),
    interaction.InteractionStage(),  # flags questions/backchannels used by text_metrics
    text_metrics.TextMetrics(),
    main_speaker.MainSpeaker(),
)

__all__ = ["DEFAULT_STAGES", "assemble"]
