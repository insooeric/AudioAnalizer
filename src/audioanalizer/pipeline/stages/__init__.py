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
    audio_quality.AudioQualityStage(),
    vad.Vad(),
    diarization.Diarization(),
    language_id.LanguageId(),
    stt.Stt(),
    align.Align(),
    prosody.Prosody(),
    text_metrics.TextMetrics(),
    interaction.InteractionStage(),
    main_speaker.MainSpeaker(),
)

__all__ = ["DEFAULT_STAGES", "assemble"]
