"""Stage registry. Order matters; the runner validates requires/provides."""

from audioanalizer.pipeline.stages import (
    align,
    assemble,
    audio_events,
    audio_quality,
    diarization,
    emotion,
    ingest,
    interaction,
    language_id,
    main_speaker,
    prosody,
    speaker_stt,
    stt,
    text_metrics,
    vad,
    word_delivery,
)

DEFAULT_STAGES = (
    ingest.Ingest(),
    vad.Vad(),
    audio_quality.AudioQualityStage(),  # needs speech regions for SNR / noise floor
    diarization.Diarization(),
    language_id.LanguageId(),
    stt.Stt(),
    speaker_stt.SpeakerStt(),  # stt.target_speaker: who said what in English conversation
    align.Align(),
    prosody.Prosody(),
    interaction.InteractionStage(),  # flags questions/backchannels used by text_metrics
    audio_events.AudioEventsStage(),  # laughter, applause ...; counted in the turns just built
    emotion.EmotionStage(),  # trained voice and text emotion per segment, word, speaker
    text_metrics.TextMetrics(),
    word_delivery.WordDelivery(),  # each word's loudness, pitch, sharpness against the speaker's
    main_speaker.MainSpeaker(),
)

__all__ = ["DEFAULT_STAGES", "assemble"]
