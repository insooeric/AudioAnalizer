"""Stage registry. Order matters; the runner validates requires/provides."""

from audioanalizer.pipeline.stages import (
    align,
    assemble,
    audio_events,
    audio_quality,
    diarization,
    ingest,
    interaction,
    language_id,
    main_speaker,
    prosody,
    speaker_stt,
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
    speaker_stt.SpeakerStt(),  # stt.target_speaker: DiCoW per speaker (English conversation)
    align.Align(),
    prosody.Prosody(),
    interaction.InteractionStage(),  # flags questions/backchannels used by text_metrics
    audio_events.AudioEventsStage(),  # laughter, applause ...; counted in the turns just built
    text_metrics.TextMetrics(),
    main_speaker.MainSpeaker(),
)

__all__ = ["DEFAULT_STAGES", "assemble"]
