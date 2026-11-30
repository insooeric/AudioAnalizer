"""Speaker-attributed transcription of multi-speaker speech (``stt.target_speaker``).

The first pass (stage ``stt``) transcribes the mix; stage ``align`` then gives each word the
speaker diarized under it. In overlapped speech the mix carries one voice's words at most,
and a word near a diarization boundary goes to whoever the boundary says. The models here are
told who speaks when, and write each speaker's words only, those under another voice included:

- ``pandemonium`` (the default): BUT-FIT/Pandemonium, Parakeet's encoder with a CTC head over the
  whole recording at once, a row per speaker, the rows attending to each other (module
  ``pandemonium``). With a first pass by parakeet-ultra, WER and speaker-attributed WER (cpWER)
  on five AMI meetings 19.85 and 20.15 %, on four ICSI meetings (held out) 14.97 and 15.76 %.
- ``dicow``: BUT-FIT/DiCoW_v3_3 (CC-BY-4.0 weights; Polok et al., "DiCoW: Diarization-Conditioned
  Whisper for Target Speaker Automatic Speech Recognition"), Whisper large-v3-turbo whose encoder
  is told, frame by frame, who speaks, over windows of one speaker's speech. The same meetings:
  AMI 25.21 and 21.14 %, ICSI 18.46 and 17.78 %; the first pass alone, each word to the speaker
  diarized under it: 23.16 and 31.92 %, 16.41 and 22.06 %.

What the stage does, when ``stt.target_speaker.backend`` is not none, diarization found at least
``min_speakers`` speakers who take turns at least ``min_changes_per_min`` times a minute or
talk over each other in at least ``min_overlap`` of their speech (conversation: on synthetic
sessions of VoxPopuli speeches, 3-7 changes a minute and no overlap, both models' words were
worse than the first pass's) and the first pass wrote at least
``min_language_share`` of its words in ``languages`` (English: both were trained on English
only):

1. Per speaker, its diarized speech in windows of at most 30 s (``speaker_windows``): its
   segments closer than ``merge_gap_sec`` share a window, ``pad_sec`` kept around.
2. Pandemonium: the recording in one pass, each word to its speaker's window around it
   (``_whole_recording``). DiCoW: per window, the STNO mask at the encoder's 50 frames/s
   (``stno_mask``): silence, the target alone, others without the target, the target in overlap
   (frames past the clip, which Whisper pads to 30 s, are silence); and the window decoded by the
   project's Whisper wrapper (``stt_models.Whisper``) with DiCoW's encoder: before the positional
   embedding and before each of the 32 encoder layers, every frame is mapped by the diagonal
   affine map of its STNO class, mixed by the mask's weights (DiCoW's FDDT; ``Dicow._encode``).
   The decoder is plain Whisper, run with timestamp tokens as DiCoW was trained
   (``Whisper.timestamped``; without them it ran words together where a segment ends); words are
   timed by DTW over its alignment heads and kept inside the speaker's diarized speech.
3. Both write what Whisper's English normalizer leaves of a transcript (their training texts):
   lower case, no marks, numbers in words, acronyms letter by letter, contractions written out,
   no "um". The first pass, which heard the same speech, lends what is missing:
   spelled numbers become digits unless ``stt.spelled_numbers`` is off
   (``stt_models.whisper_digits``); a run of single letters that makes a first-pass word near it
   becomes that word ("g c c" -> "GCC", ``join_letters``); so do the words a first-pass
   contraction stands for ("we will" -> "we'll", ``join_contractions``); the first pass's fillers
   are added where one speaker is diarized and nobody's word is (``add_fillers``). Each word then
   takes the cased, punctuated text of the first-pass word with the same letters that overlaps
   it, else closest in time, within ``format_max_shift_sec``, else the one after the first-pass
   word the word before took (``borrow_format``), without a capital the first pass gave it only
   for its place (a sentence's or a Whisper segment's start) when no sentence ends before it
   here; others stay lower case; "i" is "I" either way. A word after one whose first-pass word
   ended a sentence starts with a capital. A word still without a mark ends its sentence where
   its speaker then goes silent for long, or for less while another speaker's words start
   (``end_sentences``). The words are split into segments at sentence ends and pauses, as the
   first pass's are.
4. The result replaces the first-pass segments in ``languages``. First-pass segments in other
   languages stay, and the model's words inside them are dropped; a first-pass segment no
   diarized speech touches stays too. The segments carry their speaker, which ``align``
   keeps.

DiCoW's checkpoint is loaded as a plain ``WhisperForConditionalGeneration`` (its own code is not
run: it needs transformers 4.55); the FDDT weights, which Whisper does not have, are read
from its safetensors file. The STNO mask and the FDDT formula follow BUTSpeechFIT/DiCoW
(Apache-2.0). Its CTC head is not used (the checkpoint's generation config sets ctc_weight
0).
"""

from __future__ import annotations

import bisect
import gc
import itertools
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audioanalizer.config import TargetSpeakerConfig
from audioanalizer.pipeline.base import (
    Context,
    DiarIndex,
    DiarSegment,
    SttSegment,
    SttWord,
    union_spans,
)
from audioanalizer.pipeline.stages import pandemonium
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import canonical_lang
from audioanalizer.pipeline.stages.stt import (
    _LOAD_ERRORS,
    _STT_SR,
    _clip,
    _empty_cuda_cache,
    _to_stt_rate,
    snap_to_speech,
    split_long_region,
    split_timed_segment,
)
from audioanalizer.schema import output as S
from audioanalizer.text.tokenize import sentence_ends

FPS = 50  # Whisper encoder frames per second
_N_FRAMES = 1500  # one 30 s window
# FDDT classes in the order of the STNO mask's rows
_STNO = ("silence", "target", "non_target", "overlap")
_KEY = re.compile(r"[^\w']+")
# the pronoun "I" in lower case, alone or in "i'm", "i've", "i'll", "i'd", punctuation after it
# allowed ("i.", "i'm,"; not "i.e."): DiCoW writes it so, and so does the first pass at times
# (EN2002a and EN2002b, arm new63: 97 of its 394 "I" forms; 77 DiCoW words took one)
_LOWER_I = re.compile(r"^i(?=(?:['’](?:m|ve|ll|d))?[^\w']*$)")
# a word that ends a sentence, closing quotes and brackets ignored ("work.", "you can...")
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*$")
# a word with a mark after it, or broken off ("wor-"): end_sentences leaves it
_MARKED = re.compile(r"[-.,;:!?…–—][\"'”’)\]]*$")
# borrow_format: how far, in format_max_shift_sec, the first-pass word after the one the
# word before took may start from a word that found no first-pass word of its own
_NEXT_SHIFT_FACTOR = 2.0
# _first_index: a word the first pass capitalizes inside a sentence is still a common word
# when it writes it in lower case more than this many times as often
_COMMON_LOWER = 2
# What the models write for a word (word_key) the first pass writes whole: their training texts
# went through Whisper's English normalizer, which writes contractions out ("we'll" -> "we will",
# "Ed's" -> "ed is") and leaves fillers out. Five AMI meetings (2026-11-24): the reference holds
# 1,099 words with an apostrophe, DiCoW wrote 1 and Pandemonium none; 702 fillers, none.
_WRITTEN_OUT = {
    "won't": ("will", "not"), "can't": ("can", "not"), "cannot": ("can", "not"),
    "let's": ("let", "us"), "gonna": ("going", "to"), "wanna": ("want", "to"),
    "gotta": ("got", "to"), "okay": ("ok",),
}
_TAILS = {"n't": "not", "'re": "are", "'s": "is", "'d": "would", "'ll": "will", "'ve": "have",
          "'m": "am"}
_JOIN_GAP_SEC = 0.6  # join_contractions: at most this much silence between the words joined
# The fillers Whisper's English normalizer leaves out, as word keys
_FILLERS = frozenset({"um", "umm", "uh", "uhm", "hm", "hmm", "mm", "mmm", "mhm", "mmhmm", "uhhuh"})
# The model each backend runs when stt.target_speaker.model names none
MODELS = {"pandemonium": pandemonium.REPO, "dicow": "BUT-FIT/DiCoW_v3_3"}


# ------------------------------------------------------------------- masks and windows


def speaker_changes_per_min(diar: list[DiarSegment], gap: float = 0.5) -> float:
    """Speaker changes per minute of diarized speech: one speaker's segments less than `gap`
    apart make one turn, the turns ordered by start, a change wherever the next turn is
    someone else's (``stt.target_speaker.min_changes_per_min``)."""
    turns: list[list] = []
    for d in sorted(diar, key=lambda d: (d.start_sec, d.end_sec)):
        if turns and turns[-1][2] == d.speaker_id and d.start_sec - turns[-1][1] < gap:
            turns[-1][1] = max(turns[-1][1], d.end_sec)
        else:
            turns.append([d.start_sec, d.end_sec, d.speaker_id])
    changes = sum(a[2] != b[2] for a, b in itertools.pairwise(turns))
    speech = sum(e - s for s, e in union_spans([(d.start_sec, d.end_sec) for d in diar]))
    return 60.0 * changes / speech if speech > 0 else 0.0


def overlap_share(diar: list[DiarSegment]) -> float:
    """The share of the diarized speech (the time anyone is diarized in) in which two speakers or
    more are (``stt.target_speaker.min_overlap``)."""
    spans: dict[str, list[tuple[float, float]]] = {}
    for d in diar:
        spans.setdefault(d.speaker_id, []).append((d.start_sec, d.end_sec))
    edges = sorted((t, step) for one in spans.values() for s, e in union_spans(one)
                   for t, step in ((s, 1), (e, -1)))
    speech = over = last = 0.0
    n = 0
    for t, step in edges:
        speech += (t - last) * (n > 0)
        over += (t - last) * (n > 1)
        n, last = n + step, t
    return over / speech if speech > 0 else 0.0


def not_conversation(cfg: TargetSpeakerConfig, diar: list[DiarSegment]) -> str | None:
    """Why `diar` is speeches rather than conversation, where the first pass is better; None when
    it is conversation."""
    rate = speaker_changes_per_min(diar)
    if rate >= cfg.min_changes_per_min:
        return None
    share = overlap_share(diar)
    if share >= cfg.min_overlap:
        return None
    return (f"{rate:.1f} speaker changes a minute (needs {cfg.min_changes_per_min:g}), "
            f"{100 * share:.1f} % of the speech overlapped (needs {100 * cfg.min_overlap:g} %)")


def activity(diar: list[DiarSegment], speakers: list[str], start: float, n_frames: int) -> np.ndarray:
    """[speakers, n_frames] 0/1: who is diarized at each 20 ms frame from `start`."""
    act = np.zeros((len(speakers), n_frames), dtype=np.float32)
    index = {s: i for i, s in enumerate(speakers)}
    for d in diar:
        a = max(0, round((d.start_sec - start) * FPS))
        b = min(n_frames, round((d.end_sec - start) * FPS))
        if b > a and d.speaker_id in index:
            act[index[d.speaker_id], a:b] = 1.0
    return act


def stno_mask(act: np.ndarray, target: int) -> np.ndarray:
    """[4, T]: silence, `target` alone, others without it, `target` in overlap (rows sum to 1).
    From a [speakers, T] 0/1 activity matrix (BUTSpeechFIT/DiCoW pipeline.py)."""
    others = np.ones(act.shape[0], dtype=bool)
    others[target] = False
    silence = np.prod(1 - act, axis=0)
    nobody_else = np.prod(1 - act[others], axis=0) if others.any() else np.ones(act.shape[1])
    alone = act[target] * nobody_else
    non_target = (1 - act[target]) * (1 - nobody_else)
    overlap = act[target] - alone
    return np.stack([silence, alone, non_target, overlap]).astype(np.float32)


def speaker_windows(
    spans: list[tuple[float, float]], audio: np.ndarray, sr: int, *, max_sec: float,
    merge_gap: float, pad: float,
) -> list[tuple[float, float, list[tuple[float, float]]]]:
    """(start, end, the speaker's spans inside) windows of at most `max_sec` over one
    speaker's diarized `spans`: spans less than `merge_gap` apart are joined, joined runs
    share a window while it stays within `max_sec` with `pad` on each side, and a run too
    long for one window is cut at its quietest frames (``stt.split_long_region``)."""
    total = len(audio) / sr
    runs: list[list[float]] = []
    for s, e in sorted(spans):
        if runs and s - runs[-1][1] < merge_gap:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    inner = max_sec - 2 * pad
    pieces: list[tuple[float, float]] = []
    for s, e in runs:
        pieces.extend(split_long_region(s, e, audio, sr, inner) if e - s > inner else [(s, e)])
    out: list[tuple[float, float, list[tuple[float, float]]]] = []
    cur: list[tuple[float, float]] = []
    for s, e in pieces:
        if cur and e + pad - (cur[0][0] - pad) > max_sec:
            out.append(_window(cur, spans, pad, total))
            cur = []
        cur.append((s, e))
    if cur:
        out.append(_window(cur, spans, pad, total))
    return out


def _window(pieces, spans, pad: float, total: float):
    a, b = max(0.0, pieces[0][0] - pad), min(total, pieces[-1][1] + pad)
    inside = [(max(a, s), min(b, e)) for s, e in spans if s < b and e > a]
    return a, b, union_spans(inside)


# ------------------------------------------------------------------------- format


def word_key(text: str) -> str:
    """Lower case, letters, digits and inner apostrophes only: what DiCoW and the first pass
    share of a word."""
    return _KEY.sub("", text.lower().replace("’", "'")).strip("'")


@dataclass
class _Index:
    """The first-pass words in time order (those with a word key): key, start, end, text,
    whether the capital is only its sentence's and whether a sentence ends after it there;
    per key, the starts (sorted) and the positions of its words."""

    keys: list[str]
    starts: list[float]
    ends: list[float]
    texts: list[str]
    positional: list[bool]
    ends_sentence: list[bool]
    by_key: dict[str, tuple[list[float], list[int]]]


def _first_index(first: list[SttWord]) -> _Index:
    """The first-pass words with a word key in time order, whether a sentence ends after a
    word (`sentence_ends` of the first pass in time order), and whether a word's capital is
    only its place's: the rest of the word is lower case, it is not "I", and the word is not
    one the first pass capitalizes inside a sentence (names, acronyms), unless it writes that
    word in lower case more than ``_COMMON_LOWER`` times as often: a Whisper segment starts
    with a capital wherever it starts (EN2002b, arm new65: "color code those The results",
    "the" 157 times in lower case, twice so; "Java" 3 times each way, "M" 11 against 2)."""
    ordered = sorted(first, key=lambda x: x.start_sec)
    ends = sentence_ends([w.text for w in ordered])
    starts_sentence = [True, *ends[:-1]]
    lower = Counter(word_key(w.text) for w in ordered if w.text[:1].islower())
    inside = Counter(word_key(w.text) for w, ini in zip(ordered, starts_sentence, strict=True)
                     if not ini and w.text[:1].isupper())
    lexical = {k for k, n in inside.items() if lower[k] <= _COMMON_LOWER * n}
    index = _Index([], [], [], [], [], [], {})
    for w, end in zip(ordered, ends, strict=True):
        k = word_key(w.text)
        if k:
            starts, positions = index.by_key.setdefault(k, ([], []))
            starts.append(w.start_sec)
            positions.append(len(index.keys))
            index.keys.append(k)
            index.starts.append(w.start_sec)
            index.ends.append(w.end_sec)
            index.texts.append(w.text)
            index.positional.append(w.text[:1].isupper() and k not in lexical
                                    and not any(ch.isupper() for ch in w.text[1:])
                                    and not _LOWER_I.match(k))
            index.ends_sentence.append(end)
    return index


def _nearest(index: _Index, key: str, t: float, max_shift: float,
             end: float | None = None) -> int | None:
    """The position (`_Index`) of the first-pass word with this key whose start is closest
    to `t`, within `max_shift` s; None if there is none. With `end`, a word whose span
    overlaps [t, end] comes first, however far its start: DiCoW's DTW starts a word after a
    pause in the silence before it, the first pass's word is pulled into the speech (EN2002a,
    arm new58: "february" 1672.53-1674.31 s against a "February." starting over 1 s later)."""
    hit = index.by_key.get(key)
    if hit is None:
        return None
    starts, positions = hit
    hi = t + max_shift if end is None else max(t + max_shift, end)
    best = None
    for j in range(bisect.bisect_left(starts, t - max_shift), len(starts)):
        if starts[j] > hi:
            break
        p = positions[j]
        rank = (not (end is not None and starts[j] < end and index.ends[p] > t), abs(starts[j] - t))
        if (not rank[0] or rank[1] <= max_shift) and (best is None or rank < best[0]):
            best = (rank, p)
    return None if best is None else best[1]


def join_letters(words: list[SttWord], first: list[SttWord], max_shift: float,
                 index: _Index | None = None) -> list[SttWord]:
    """DiCoW spells acronyms letter by letter ("the g c c"): a run of two or more one-letter
    words whose letters make a first-pass word starting within `max_shift` s of the run
    ("GCC") becomes one word, from the run's first letter to its last. Returns the words.
    `index`: _first_index(first), when the caller has it already."""
    if max_shift <= 0:
        return words
    if index is None:
        index = _first_index(first)
    out: list[SttWord] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and len(k := word_key(words[j].text)) == 1 and k.isalpha():
            j += 1
        for end in range(j, i + 1, -1):  # the longest run from i first, two letters at least
            key = "".join(word_key(w.text) for w in words[i:end])
            if _nearest(index, key, words[i].start_sec, max_shift) is not None:
                run = words[i:end]
                conf = [w.confidence for w in run if w.confidence is not None]
                out.append(SttWord(text=key, start_sec=run[0].start_sec, end_sec=run[-1].end_sec,
                                   confidence=float(np.mean(conf)) if conf else None,
                                   speaker_id=run[0].speaker_id, raw=" " + key))
                i = end
                break
        else:
            out.append(words[i])
            i += 1
    return out


def written_out(key: str) -> tuple[str, ...] | None:
    """The words (keys) the models write for a word of key `key`; None: the word itself."""
    if key in _WRITTEN_OUT:
        return _WRITTEN_OUT[key]
    for tail, word in _TAILS.items():
        if key.endswith(tail) and len(key) > len(tail):
            return key[: -len(tail)], word
    return None


_Forms = dict[str, tuple[list[float], list[tuple[tuple[str, ...], str]]]]


def contracted_forms(first: list[SttWord]) -> _Forms:
    """The first-pass words the models write out (``written_out``), by the first word they write
    for it: the starts, sorted, and for each the words they write and its own key."""
    forms: _Forms = {}
    for w in sorted(first, key=lambda x: x.start_sec):
        key = word_key(w.text)
        parts = written_out(key)
        if parts:
            starts, found = forms.setdefault(parts[0], ([], []))
            starts.append(w.start_sec)
            found.append((parts, key))
    return forms


def join_contractions(words: list[SttWord], forms: _Forms, max_shift: float) -> list[SttWord]:
    """The words of `words` in a row that are what the models write for one first-pass word
    (`forms`: ``contracted_forms``) starting within `max_shift` s of them, the closest, as that
    one word ("we will" beside the first pass's "we'll"; ``borrow_format`` then gives it the
    first pass's text). Returns the words. Six AMI meetings: per-speaker word error rate with
    contractions as they are said 33.4 -> 26.5 % for DiCoW, 32.3 -> 25.0 % for Pandemonium."""
    if max_shift <= 0 or not forms:
        return words
    keys = [word_key(w.text) for w in words]
    out: list[SttWord] = []
    i = 0
    while i < len(words):
        starts, found = forms.get(keys[i], ([], []))
        t = words[i].start_sec
        best = None
        for j in range(bisect.bisect_left(starts, t - max_shift),
                       bisect.bisect_right(starts, t + max_shift)):
            parts, whole = found[j]
            run = words[i:i + len(parts)]
            if tuple(keys[i:i + len(parts)]) != parts or any(
                    b.start_sec - a.end_sec > _JOIN_GAP_SEC for a, b in itertools.pairwise(run)):
                continue
            rank = (abs(starts[j] - t), -len(parts))
            if best is None or rank < best[0]:
                best = (rank, run, whole)
        if best is None:
            out.append(words[i])
            i += 1
            continue
        _rank, run, whole = best
        conf = [w.confidence for w in run if w.confidence is not None]
        out.append(SttWord(text=whole, start_sec=run[0].start_sec, end_sec=run[-1].end_sec,
                           confidence=float(np.mean(conf)) if conf else None,
                           speaker_id=run[0].speaker_id, raw=" " + whole))
        i += len(run)
    return out


def add_fillers(speakers: dict[str, list[tuple[float, float, list[SttWord]]]],
                first: list[SttWord], diar: list[DiarSegment]) -> int:
    """Add the first pass's fillers ("um", "mm-hmm": the models write none) where exactly one
    speaker is diarized and no speaker's word is, to that speaker's window around them.
    `speakers`: each speaker's windows (start, end, words in order of time). In place; returns
    how many."""
    fillers = [w for w in first if word_key(w.text) in _FILLERS]
    if not fillers:
        return 0
    near = DiarIndex(diar)
    spans = union_spans([(w.start_sec, w.end_sec) for windows in speakers.values()
                         for _a, _b, ws in windows for w in ws])
    starts = [a for a, _b in spans]
    n = 0
    for f in fillers:
        mid = 0.5 * (f.start_sec + f.end_sec)
        here = {d.speaker_id for d in near.overlapping(mid, mid)
                if d.start_sec <= mid <= d.end_sec}
        if len(here) != 1:
            continue
        k = bisect.bisect_right(starts, f.end_sec - 0.02) - 1
        if k >= 0 and spans[k][1] > f.start_sec + 0.02:
            continue
        spk = here.pop()
        for a, b, ws in speakers.get(spk, ()):
            if a <= mid <= b:
                ws.append(SttWord(text=word_key(f.text), start_sec=f.start_sec, end_sec=f.end_sec,
                                  confidence=f.confidence, speaker_id=spk,
                                  raw=" " + word_key(f.text)))
                ws.sort(key=lambda w: w.start_sec)
                n += 1
                break
    return n


def borrow_format(words: list[SttWord], first: list[SttWord], max_shift: float,
                  index: _Index | None = None) -> int:
    """Give each of `words` (DiCoW's) the text of the `first`-pass word with the same key
    that overlaps it, else whose start is closest to its own, within `max_shift` s
    (``_nearest``); else, when the word before it took a first-pass word, the one after that
    in the first pass if it has this key and starts within ``_NEXT_SHIFT_FACTOR`` times
    `max_shift` s (ES2004a, arm new63: the first pass's "that. So," at 582.79 and 584.00 s,
    DiCoW's "that so" at 581.96 and 582.18 s); the others their own text. "i" becomes "I",
    borrowed or not (``_LOWER_I``). A capital the first pass gave a word only for its place
    (``_first_index``) is dropped unless the word before it ends a sentence here (TS3003a, arm
    new59: "hennibal And just", "because You know"); a word in lower case after a word that took
    one ending a sentence in the first pass starts with a capital (arm new63, five AMI
    meetings: 405 such words, as "gone. good start", "trying to do. but I"; the first pass's
    next word was another speaker's, or another form: "It's" for DiCoW's "it is"). In place,
    raw text included; returns how many borrowed. `index`: _first_index(first), when the
    caller has it already."""
    if index is None:
        index = _first_index(first)
    n = 0
    prev = None  # the position the word before took
    for i, w in enumerate(words):
        key = word_key(w.text)
        p = _nearest(index, key, w.start_sec, max_shift, w.end_sec) if max_shift > 0 else None
        if (p is None and prev is not None and prev + 1 < len(index.keys)
                and index.keys[prev + 1] == key
                and abs(index.starts[prev + 1] - w.start_sec) <= _NEXT_SHIFT_FACTOR * max_shift):
            p = prev + 1
        if p is not None:
            text = _LOWER_I.sub("I", index.texts[p])
            if index.positional[p] and i > 0 and not _SENTENCE_END.search(words[i - 1].text):
                text = text[0].lower() + text[1:]
            w.text = text
            n += 1
        else:
            w.text = _LOWER_I.sub("I", w.text)
        if prev is not None and index.ends_sentence[prev] and w.text[:1].islower():
            w.text = w.text[0].upper() + w.text[1:]
        w.raw = " " + w.text
        prev = p
    return n


def end_sentences(speakers: dict[str, list[SttWord]], pause: float | None,
                  turn_pause: float | None) -> int:
    """Put a period on each word without a mark after which its speaker says nothing for `pause`
    s, or for `turn_pause` s while another speaker's word starts (None: never), and a capital on
    the speaker's next word. `speakers`: each speaker's words in order of time, over the whole
    file. In place, raw text included; returns how many. A speaker's last word ends a sentence.
    Six AMI meetings: 54 % of the unmarked words whose speaker stays silent 5 s end a sentence in
    the reference; of the pauses of 1.5-5 s, 44 % with another speaker's word in them, 15 %
    without (a speaker looking for a word)."""
    starts = {s: [w.start_sec for w in ws] for s, ws in speakers.items()}
    n = 0
    for spk, ws in speakers.items():
        others = [x for s, x in starts.items() if s != spk]
        for w, nxt in zip(ws, [*ws[1:], None], strict=True):
            if _MARKED.search(w.text):
                continue
            gap = math.inf if nxt is None else nxt.start_sec - w.end_sec
            ends = pause is not None and gap >= pause
            if not ends and nxt is not None and turn_pause is not None and gap >= turn_pause:
                ends = any(bisect.bisect_left(x, w.end_sec) < bisect.bisect_left(x, nxt.start_sec)
                           for x in others)
            if not ends:
                continue
            w.text += "."
            w.raw = " " + w.text
            n += 1
            if nxt is not None and nxt.text[:1].islower():
                nxt.text = nxt.text[0].upper() + nxt.text[1:]
                nxt.raw = " " + nxt.text
    return n


def capitalize_first(seg: SttSegment) -> None:
    """Upper-case the first letter of a segment that starts with an all-lower-case word."""
    if seg.words and seg.words[0].text.islower():
        w = seg.words[0]
        w.text = w.text[:1].upper() + w.text[1:]
        w.raw = " " + w.text
        seg.text = "".join(x.raw or "" for x in seg.words).strip()


# -------------------------------------------------------------------------- model


class Dicow(M.Whisper):
    """DiCoW through the Whisper wrapper: ``_encode`` runs the encoder with FDDT under the
    STNO mask set by ``transcribe_speaker``; decoding (with timestamp tokens), fallback and
    DTW word timing are the wrapper's."""

    timestamped = True
    remember_encoding = False  # the encoder's output depends on the mask as well as the audio
    # CUDA-graph decoding (Whisper's): stt.target_speaker.graph_decode, set at every load; the
    # router's stt.graph_decode does not reach this stage's model.
    graph_decode = False

    def __init__(self, processor, model, device: str, scale, shift):
        super().__init__(processor, model, device)
        self._scale, self._shift = scale, shift  # [layers + 1, 4, d]; 0: before the positions
        self._mask = None

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Dicow:
        torch = M._torch()
        from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

        dtype = torch.float16 if device == "cuda" else torch.float32
        kw = M._pretrained_kwargs(cache_dir, offline)
        config = WhisperConfig.from_pretrained(repo, **kw)
        processor = WhisperProcessor.from_pretrained(repo, **kw)
        model = M._from_pretrained(WhisperForConditionalGeneration, repo, device, config=config,
                                   dtype=dtype, attn_implementation="eager", **kw)
        model.eval()
        scale, shift = fddt_weights(_weights_file(repo, cache_dir, offline), config.encoder_layers)
        return cls(processor, model, device, scale.to(device, dtype), shift.to(device, dtype))

    def transcribe_speaker(
        self, clip: np.ndarray, sr: int, stno: np.ndarray, *, language: str, beam_size: int,
    ) -> M.WhisperTranscript:
        """Decode the target speaker of `stno` ([4, T] at 50 frames/s from the clip's start)."""
        self._mask = self._masks([stno])
        try:
            return self.transcribe(clip, sr, language=language, beam_size=beam_size, keywords=[],
                                   word_timestamps=True)
        finally:
            self._mask = None

    def transcribe_speakers(
        self, clips: list[np.ndarray], sr: int, stnos: list[np.ndarray], *, language: str,
        beam_size: int,
    ) -> list[M.WhisperTranscript]:
        """``transcribe_speaker`` of several windows, their encoder and first decode batched
        (``Whisper.transcribe_many``)."""
        if len(clips) != len(stnos):
            raise ValueError(f"{len(clips)} clips for {len(stnos)} masks")
        self._mask = self._masks(stnos)
        try:
            return self.transcribe_many(clips, sr, language=language, beam_size=beam_size,
                                        keywords=[], word_timestamps=True)
        finally:
            self._mask = None

    def _masks(self, stnos: list[np.ndarray]):
        """[len(stnos), 1500, 4] STNO masks over the 30 s encoder frames: past a mask's end
        (the window's padding) silence."""
        torch = M._torch()
        m = np.zeros((len(stnos), _N_FRAMES, 4), dtype=np.float32)
        m[:, :, 0] = 1.0
        for i, stno in enumerate(stnos):
            n = min(_N_FRAMES, stno.shape[1])
            m[i, :n] = stno[:, :n].T
        return torch.from_numpy(m).to(self.model.device, self.model.dtype)

    def _encode_many(self, clips: list[np.ndarray], sr: int):
        torch = M._torch()
        from transformers.modeling_outputs import BaseModelOutput

        if self._mask is None:
            raise RuntimeError("Dicow decodes only through transcribe_speaker(s)")
        if self._mask.shape[0] != len(clips):
            raise RuntimeError(f"{self._mask.shape[0]} masks for {len(clips)} clips")
        feats = self._features(clips, sr)
        enc = self.model.get_encoder()
        gelu = torch.nn.functional.gelu
        x = gelu(enc.conv2(gelu(enc.conv1(feats)))).permute(0, 2, 1)
        x = self._fddt(0, x)
        x = x + enc.embed_positions.weight[: x.shape[1]]
        for i, layer in enumerate(enc.layers):
            x = self._fddt(i + 1, x)
            out = layer(x, None)
            x = out[0] if isinstance(out, tuple) else out
        return BaseModelOutput(last_hidden_state=enc.layer_norm(x))

    def _fddt(self, k: int, x):
        m = self._mask[:, : x.shape[1]]
        return x * (m @ self._scale[k]) + m @ self._shift[k]


def _weights_file(repo: str, cache_dir: Path, offline: bool) -> Path:
    if Path(repo).is_dir():
        return Path(repo) / "model.safetensors"
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, "model.safetensors", cache_dir=str(cache_dir),
                                local_files_only=offline))


def fddt_weights(path: Path, n_layers: int):
    """(scale, shift), each [n_layers + 1, 4, d]: DiCoW's diagonal FDDT maps, row 0 the one
    before the positional embedding (``initial_fddt``), row i + 1 the one before layer i,
    classes in STNO order. ValueError when the file has none (not a DiCoW checkpoint)."""
    torch = M._torch()
    from safetensors import safe_open

    names = ["model.encoder.initial_fddt"] + [f"model.encoder.fddts.{i}" for i in range(n_layers)]
    scale, shift = [], []
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        for name in names:
            need = [f"{name}.{c}_linear.{p}" for c in _STNO for p in ("weight", "bias")]
            if not all(k in keys for k in need):
                raise ValueError(f"{path}: no {name} (not a DiCoW checkpoint)")
            scale.append(torch.stack([f.get_tensor(f"{name}.{c}_linear.weight") for c in _STNO]))
            shift.append(torch.stack([f.get_tensor(f"{name}.{c}_linear.bias") for c in _STNO]))
    return torch.stack(scale).float(), torch.stack(shift).float()


# -------------------------------------------------------------------------- stage


def _speakers(ctx: Context) -> list[str]:
    return sorted({d.speaker_id for d in ctx.diar_segments})


def converses(ctx: Context) -> bool:
    """Whether the stage can take the file as far as is known before any transcript: it is on,
    and diarization found enough speakers in conversation."""
    cfg = ctx.config.stt.target_speaker
    if cfg.backend == "none" or ctx.config.stt.backend == "none":
        return False
    if len(_speakers(ctx)) < cfg.min_speakers:
        return False
    return not_conversation(cfg, ctx.diar_segments) is None


def first_pass_share(ctx: Context) -> tuple[list[SttSegment], float]:
    """The first pass's segments in the stage's languages, and their share of its words."""
    langs = {canonical_lang(x) for x in ctx.config.stt.target_speaker.languages}
    mine = [s for s in ctx.stt_segments if canonical_lang(s.language) in langs]
    return mine, _words(mine) / max(1, _words(ctx.stt_segments))


def model_id(cfg: TargetSpeakerConfig) -> str:
    """The model the stage runs: ``stt.target_speaker.model``, else its backend's."""
    return cfg.model or MODELS[cfg.backend]


def _pandemonium_file(ctx: Context) -> Path:
    """Pandemonium's weights: the file ``scripts/download_models.py`` made from the published
    checkpoint, or the local safetensors file the config names."""
    local = ctx.config.stt.target_speaker.model
    if local and Path(local).is_file():
        return Path(local)
    return pandemonium.weights_path(ctx.config.models_dir)


def model_here(ctx: Context) -> bool:
    """Whether the stage's model is on this computer (``weights_here``)."""
    cfg = ctx.config.stt.target_speaker
    if cfg.backend == "pandemonium":
        return _pandemonium_file(ctx).is_file()
    return weights_here(ctx, model_id(cfg))


def takes(ctx: Context) -> bool:
    """Whether the stage will write over the first pass now in the context."""
    if not ctx.stt_segments or not converses(ctx):
        return False
    mine, share = first_pass_share(ctx)
    return bool(mine) and share >= ctx.config.stt.target_speaker.min_language_share


def weights_here(ctx: Context, repo: str) -> bool:
    """Whether the model `repo` (the stage's, or its first pass's) is on this computer: its load
    needs no download."""
    try:
        return _weights_file(repo, ctx.config.models_dir / "hub", True).is_file()
    except Exception:  # noqa: BLE001 - not in the cache, no huggingface_hub, a broken cache
        return False


class SpeakerStt:
    name = "speaker_stt"
    requires = ("audio", "stt_segments", "diar_segments")
    provides = ("stt_segments",)

    def __init__(self) -> None:
        self._models: dict[tuple[str, str], Dicow | pandemonium.Pandemonium] = {}

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.stt.target_speaker
        if cfg.backend == "none" or ctx.config.stt.backend == "none" or not ctx.stt_segments:
            return
        speakers = _speakers(ctx)
        if len(speakers) < cfg.min_speakers:
            return
        why = not_conversation(cfg, ctx.diar_segments)
        if why is not None:  # speeches: the first pass is better
            ctx.extras["target_speaker"] = f"skipped: {why}"
            return
        langs = {canonical_lang(x) for x in cfg.languages}
        mine, share = first_pass_share(ctx)
        if not mine or share < cfg.min_language_share:
            ctx.warn("TARGET_SPEAKER_SKIPPED",
                     f"speaker_stt: {share:.0%} of the transcript is in {sorted(langs)} "
                     f"(needs {cfg.min_language_share:.0%}); the first-pass transcript is kept")
            return
        language = cfg.languages[0]
        try:
            model = self._load(ctx)
        except _LOAD_ERRORS as exc:
            ctx.warn("TARGET_SPEAKER_UNAVAILABLE",
                     f"speaker_stt: {model_id(cfg)!r} unavailable ({type(exc).__name__}: {exc}); "
                     "the first-pass transcript is kept")
            return
        try:
            segments = self._transcribe(ctx, model, speakers, language)
        finally:
            model = None
            self._models.clear()
            gc.collect()
            _empty_cuda_cache()
        others = [s for s in ctx.stt_segments if canonical_lang(s.language) not in langs]
        near = DiarIndex(ctx.diar_segments)  # the segments that may overlap each one
        untouched = [s for s in mine if not _diarized(s, near.overlapping(s.start_sec, s.end_sec))]
        ctx.stt_segments = sorted(segments + others + untouched, key=lambda s: (s.start_sec, s.end_sec))
        info = S.ModelInfo(name=cfg.backend, model=model_id(cfg),
                           dtype=(M.whisper_dtype_name(ctx.device) if cfg.backend == "dicow"
                                  else M.torch_dtype_name(ctx.device)),
                           languages=[canonical_lang(language)])
        ctx.pipeline_info.stt_models = [i for i in ctx.pipeline_info.stt_models
                                        if not set(i.languages or []) <= langs] + [info]
        ctx.pipeline_info.stt = info
        for lang in langs:
            ctx.stt_model_used[lang] = _label(cfg)

    def _load(self, ctx: Context) -> Dicow | pandemonium.Pandemonium:
        cfg = ctx.config.stt.target_speaker
        key = (model_id(cfg), ctx.device)
        if cfg.backend == "pandemonium":
            if key not in self._models:
                self._models[key] = pandemonium.Pandemonium.load(_pandemonium_file(ctx),
                                                                 device=ctx.device)
            return self._models[key]
        if key not in self._models:
            self._models[key] = Dicow.load(key[0], device=ctx.device,
                                           cache_dir=ctx.config.models_dir / "hub",
                                           offline=ctx.config.offline)
        model = self._models[key]
        model.set_sdpa(cfg.sdpa)
        model.graph_decode = cfg.graph_decode
        model.lagged_stop = ctx.config.stt.lagged_stop
        model.loop_stop = cfg.loop_stop
        return model

    def _transcribe(self, ctx: Context, model: Dicow | pandemonium.Pandemonium,
                    speakers: list[str], language: str) -> list[SttSegment]:
        cfg = ctx.config.stt.target_speaker
        assert ctx.audio is not None, "speaker_stt requires ctx.audio"
        audio = _to_stt_rate(ctx.audio, ctx.sample_rate)
        langs = {canonical_lang(x) for x in cfg.languages}
        first = [w for s in ctx.stt_segments if canonical_lang(s.language) in langs for w in s.words]
        foreign = union_spans([(s.start_sec, s.end_sec) for s in ctx.stt_segments
                               if canonical_lang(s.language) not in langs])
        label = _label(cfg)
        # built once: `first` does not change across windows (it was rebuilt for each window)
        index = _first_index(first)
        forms = contracted_forms(first)
        d_start = np.array([d.start_sec for d in ctx.diar_segments], dtype=float)
        d_end = np.array([d.end_sec for d in ctx.diar_segments], dtype=float)
        jobs: list[_Window] = []
        for k, spk in enumerate(speakers):
            spans = [(d.start_sec, d.end_sec) for d in ctx.diar_segments if d.speaker_id == spk]
            for a, b, inside in speaker_windows(spans, audio, _STT_SR, max_sec=cfg.max_window_sec,
                                                merge_gap=cfg.merge_gap_sec, pad=cfg.pad_sec):
                # only segments near the window can mark a frame of it (1 s of margin)
                near = np.flatnonzero((d_end > a - 1.0) & (d_start < b + 1.0))
                jobs.append(_Window(k, spk, a, b, inside, near))

        def stno(job: _Window) -> np.ndarray:
            act = activity([ctx.diar_segments[i] for i in job.near], speakers, job.a,
                           round((job.b - job.a) * FPS))
            return stno_mask(act, job.k)

        whole = cfg.backend == "pandemonium"  # the recording in one pass, in its own times
        if whole:
            results = _whole_recording(model, audio, jobs, ctx.diar_segments, speakers, language)
        else:
            results = _decode_windows(model, audio, jobs, stno, language, cfg.beam_size,
                                      cfg.batch_windows)
        written: list[list[SttWord]] = []  # one a window
        for job, res in zip(jobs, results, strict=True):
            spk, a, b, inside = job.spk, job.a, job.b, job.inside
            if ctx.config.stt.whisper_drop_fillers and not whole:
                res = M.strip_whisper_fillers(res)
            if ctx.config.stt.spelled_numbers != "off":  # the models spell them out
                res = M.whisper_digits(res)
            off, end = (0.0, len(audio) / _STT_SR) if whole else (a, b)
            words = [
                SttWord(text=w.text.strip(), start_sec=min(end, off + float(w.start)),
                        end_sec=min(end, max(off + float(w.start), off + float(w.end))),
                        confidence=float(w.probability), speaker_id=spk, raw=w.text)
                for w in res.words if w.text and w.text.strip()
            ]
            snap_to_speech(words, inside or [(a, b)])
            words = [w for w in words if not _inside(0.5 * (w.start_sec + w.end_sec), foreign)]
            words = join_letters(words, first, cfg.format_max_shift_sec, index)
            written.append(join_contractions(words, forms, cfg.format_max_shift_sec))
        if cfg.format_max_shift_sec > 0:
            around: dict[str, list[tuple[float, float, list[SttWord]]]] = {}
            for job, words in zip(jobs, written, strict=True):
                around.setdefault(job.spk, []).append((job.a, job.b, words))
            add_fillers(around, first, ctx.diar_segments)
        found: list[SttSegment] = []  # one a window, its words formatted
        for job, res, words in zip(jobs, results, written, strict=True):
            spk = job.spk
            if not words:
                continue
            borrow_format(words, first, cfg.format_max_shift_sec, index)
            found.append(SttSegment(start_sec=words[0].start_sec, end_sec=words[-1].end_sec,
                                    text="", language=language, avg_logprob=res.avg_logprob,
                                    no_speech_prob=res.no_speech_prob, words=words,
                                    speaker_id=spk, model=label))
        by_speaker: dict[str, list[SttWord]] = {}
        for seg in found:
            by_speaker.setdefault(seg.speaker_id or "", []).extend(seg.words)
        for ws in by_speaker.values():
            ws.sort(key=lambda w: w.start_sec)
        end_sentences(by_speaker, cfg.end_pause_sec, cfg.turn_end_pause_sec)
        out: list[SttSegment] = []
        for seg in found:
            seg.text = " ".join(w.text for w in seg.words)
            for part in split_timed_segment(seg, seg.words):
                part.speaker_id = seg.speaker_id
                capitalize_first(part)
                out.append(part)
        return out


@dataclass
class _Window:
    """One window to decode: the target speaker (index, id), the window's span, the target's
    spans inside it, and the indices of the diarized segments near it."""

    k: int
    spk: str
    a: float
    b: float
    inside: list[tuple[float, float]]
    near: np.ndarray


def _decode_windows(
    model: Dicow, audio: np.ndarray, jobs: list[_Window], stno: Callable[[_Window], np.ndarray],
    language: str, beam_size: int, batch: int,
) -> list[M.WhisperTranscript]:
    """DiCoW's transcript of every window, in the order of `jobs`. With `batch` above 1 the
    windows are decoded `batch` at a time, longest first (windows of a length decode for
    about as many steps, and a batch decodes until its longest text ends); a batch the GPU
    has no memory for is split in halves. Masks and clips are made per batch; the next
    batch's log-mel features are made on a worker thread while this one decodes (the same
    features, taken by the next batch's encoder: ``Whisper._features_ahead``), and those
    not taken are dropped at the end."""
    if batch <= 1:
        return [model.transcribe_speaker(_clip(audio, j.a, j.b), _STT_SR, stno(j),
                                         language=language, beam_size=beam_size) for j in jobs]
    order = sorted(range(len(jobs)), key=lambda i: jobs[i].b - jobs[i].a, reverse=True)
    results: list[M.WhisperTranscript | None] = [None] * len(jobs)
    ahead = getattr(model, "_features_ahead", None)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        nxt = order[s + batch : s + 2 * batch]
        if ahead is not None and nxt:  # kept beside this batch's, which it has not taken yet
            ahead([_clip(audio, jobs[i].a, jobs[i].b) for i in nxt], _STT_SR, thread=True,
                  keep=True)
        got = _decode_batch(model, audio, [jobs[i] for i in idx], stno, language, beam_size)
        for i, res in zip(idx, got, strict=True):
            results[i] = res
    if ahead is not None and hasattr(model, "forget_encoding"):
        model.forget_encoding()  # features made ahead and not taken (a batch split in halves)
    return results  # type: ignore[return-value]  # every slot filled


def _decode_batch(
    model: Dicow, audio: np.ndarray, jobs: list[_Window], stno: Callable[[_Window], np.ndarray],
    language: str, beam_size: int,
) -> list[M.WhisperTranscript]:
    alone = False
    try:
        return model.transcribe_speakers([_clip(audio, j.a, j.b) for j in jobs], _STT_SR,
                                         [stno(j) for j in jobs], language=language,
                                         beam_size=beam_size)
    except Exception as exc:  # CUDA's out-of-memory and generate's batch cut are handled
        alone = len(jobs) > 1 and M.whisper_batch_cut(exc)
        if not alone and (type(exc).__name__ != "OutOfMemoryError" or len(jobs) == 1):
            raise
    # out of the except block: its traceback, which holds the batch's tensors, is gone
    if alone:
        # a window decoded again from its last timestamp beside a finished one (generate
        # cannot drop that one from a batch given encoder outputs): each window alone, as
        # before the windows were batched
        return [res for j in jobs
                for res in _decode_batch(model, audio, [j], stno, language, beam_size)]
    _empty_cuda_cache()
    h = len(jobs) // 2
    return (_decode_batch(model, audio, jobs[:h], stno, language, beam_size)
            + _decode_batch(model, audio, jobs[h:], stno, language, beam_size))


def _whole_recording(
    model: pandemonium.Pandemonium, audio: np.ndarray, jobs: list[_Window],
    diar: list[DiarSegment], speakers: list[str], language: str,
) -> list[M.WhisperTranscript]:
    """Pandemonium's words of the whole recording as a transcript per window of `jobs`, timed from
    the recording's start: each word in its speaker's window around it, else the closest one."""
    spans = [[(d.start_sec, d.end_sec) for d in diar if d.speaker_id == s] for s in speakers]
    words: list[list[M.WhisperWord]] = [[] for _ in jobs]
    own: dict[int, list[int]] = {}
    for i, job in enumerate(jobs):
        own.setdefault(job.k, []).append(i)
    for k, row in enumerate(model.transcribe(audio, spans)):
        mine = own.get(k, [])
        for w in row:
            mid = 0.5 * (w.start + w.end)
            at = min(mine, key=lambda i: max(jobs[i].a - mid, mid - jobs[i].b, 0.0), default=None)
            if at is not None:
                words[at].append(w)
    return [
        M.WhisperTranscript(
            text="".join(w.text for w in ws).strip(), language=language, language_probability=None,
            avg_logprob=(float(np.mean([math.log(max(w.probability, 1e-9)) for w in ws]))
                         if ws else None),
            no_speech_prob=None, words=ws)
        for ws in words]


def _label(cfg: TargetSpeakerConfig) -> str:
    return f"{cfg.backend}:{model_id(cfg)}"


def _words(segs: list[SttSegment]) -> int:
    return sum(len(s.words) or len(s.text.split()) for s in segs)


def _diarized(seg: SttSegment, diar: list[DiarSegment]) -> bool:
    return any(d.start_sec < seg.end_sec and seg.start_sec < d.end_sec for d in diar)


def _inside(t: float, spans: list[tuple[float, float]]) -> bool:
    i = bisect.bisect_right([s for s, _e in spans], t) - 1
    return i >= 0 and t < spans[i][1]
