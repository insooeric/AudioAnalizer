"""The offline HTML view (audioanalizer view): the JSON goes in whole and cannot end the page's script."""

import json
import re

from typer.testing import CliRunner

from audioanalizer import cli, viewer


def _data(text: str = "hello") -> dict:
    return {
        "input": {"file_name": "talk.mp3", "duration_sec": 4.0},
        "speakers": [{"id": "SPK_00", "speech_share": 1.0, "total_speech_sec": 3.0, "affect": {},
                      "emotion": {"voice_mix": {"anger": 0.2, "neutral": 0.8}, "voice_top": "neutral"}}],
        "transcript": {"segments": [{"speaker_id": "SPK_00", "start_sec": 0.5, "end_sec": 3.5, "language": "en",
                                     "text": text, "words": [{"text": text, "start_sec": 0.5, "end_sec": 3.5,
                                                              "emotion": {"voice": {"anger": 0.6, "neutral": 0.4}}}]}]},
        "emotion": {"voice_mix": {"anger": 0.2, "neutral": 0.8}, "voice_top": "neutral", "voice_sec": 3.0,
                    "word_window_sec": 1.5},
    }


def _embedded(page: str) -> dict:
    m = re.search(r'<script id="aa-data" type="application/json">(.*?)</script>', page, re.DOTALL)
    assert m is not None
    return json.loads(m.group(1))


def test_the_json_is_embedded_whole_and_cannot_close_the_script():
    nasty = "</script><script>alert(1)</script><!-- 안녕 -->"
    page = viewer.render(_data(nasty), "talk.mp3")
    assert nasty not in page and "<!-- 안녕" not in page
    assert _embedded(page) == _data(nasty)  # the escapes are JSON's own: the same data back
    assert 'const AUDIO_SRC = "talk.mp3";' in page


def test_write_finds_the_audio_beside_the_json(tmp_path):
    (tmp_path / "talk.mp3").write_bytes(b"\0")
    src = tmp_path / "out.json"
    src.write_text(json.dumps(_data()), encoding="utf-8")
    out = viewer.write(src)
    assert out == tmp_path / "out.html"
    page = out.read_text(encoding="utf-8")
    assert 'const AUDIO_SRC = "talk.mp3";' in page and _embedded(page)["emotion"]["voice_top"] == "neutral"
    (tmp_path / "talk.mp3").unlink()  # no audio: the page plays nothing
    assert 'const AUDIO_SRC = "";' in viewer.write(src, tmp_path / "x.html").read_text(encoding="utf-8")


def test_view_command(tmp_path):
    src = tmp_path / "a.json"
    src.write_text(json.dumps(_data()), encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["view", str(src), "-o", str(tmp_path / "v.html")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "v.html").is_file()
    res = CliRunner().invoke(cli.app, ["view", str(tmp_path / "missing.json")])
    assert res.exit_code == 2 and "no such file" in res.output


def test_the_page_has_a_player_outside_what_a_re_render_replaces():
    """Changing the colour source rewrites <main>: the audio and its controls sit outside it, so playback goes on;
    the audio can also be opened from the page when none is linked."""
    page = viewer.render(_data(), None)
    main_at, audio_at, player_at = page.index('<main id="main">'), page.index('<audio id="audio"'), page.index('<div id="player"')
    assert main_at < audio_at < player_at and page.index("</main>") < audio_at
    assert 'id="afile"' in page and 'accept="audio/*,video/*"' in page  # Open audio
    for hook in ('id="pp"', 'id="prate"', 'id="pfollow"', 'id="pnow"', "data-play=", "data-spk=",
                 'id="playhead"', "function speakerRanges", "function mark(", "function noteOf("):
        assert hook in page, hook
    assert 'const AUDIO_SRC = "";' in page
    # the player is moved into the timeline's panel at each render (and out of <main> before it is rewritten);
    # the timeline is the position bar; the transcript scrolls in its own box, never the page
    assert 'id="pseek"' not in page and 'id="phome"' in page and 'id="pslot"' in page
    assert 'getElementById("phome").appendChild(playerEl)' in page and 'getElementById("pslot").replaceWith(playerEl)' in page
    assert 'role="slider"' in page and "tl.onpointerdown" in page
    assert 'class="tbox"' in page and "function showRow(" in page and "scrollIntoView" not in page


def test_a_neutral_top_gives_way_faintly_to_a_strong_second_label():
    """User's ask (2026-11-26): with "leave neutral out", a word whose most probable label is neutral but whose
    strongest other label reaches 25 % is tinted faintly (dotted) in that label's colour; the timeline's segment
    likewise (dashed), and "who is speaking now" names both. The rule is the page's script (checked in a browser);
    this keeps its pieces in place."""
    page = viewer.render(_data(), None)
    assert "const SECOND_MIN = 0.25;" in page
    assert "second: true, over: top[0], overP: top[1]" in page  # topOf: the second label after a neutral top
    assert "underline dotted" in page and 'stroke-dasharray="3 2"' in page  # word and timeline segment
    assert "then ${one}" in page and "${esc(t.label)} ${pct(t.p)}" in page  # topText: "neutral 45%, then sadness 37%"
    assert "${secondNote()}" in page  # the transcript's heading explains it


def test_detailed_shows_the_top_familys_top_fine_label():
    """Fine labels (schema 0.7.0): a "Detailed" colouring, first and the default where the JSON has fine labels; a
    stretch shows its most probable family (the same neutral rule) and that family's most probable fine label; the
    recording's fifteen as bars, each speaker's fine_top as a tag, a "Detailed" column on hover."""
    page = viewer.render(_data(), None)
    assert 'data-src="fine"' in page and 'state.source = hasFine(data) ? "fine"' in page
    assert "families(emo.fine)" in page and "bestIn(emo.fine, t.label)" in page
    assert "Fifteen finer labels" in page and "detailed: ${esc(e.fine_top)}" in page
    assert 'col("Detailed (15 labels, sums to 100%)"' in page and "fineNote(ge.fine)" in page


def test_the_voice_model_s_tested_figures_say_how_far_to_trust_its_labels():
    """Selective labels (schema 0.9.0): a panel of each language heard with the model's test figures (or "not
    measurable"), a "sure" mark on segments at their language's threshold, sure or not in every tip, and "only sure
    voice labels" (voice source) leaving the rest uncoloured. The rules are the page's script (checked in a browser);
    this keeps its pieces in place."""
    page = viewer.render(_data(), None)
    assert "function selectiveHtml(data)" in page and "html += selectiveHtml(data);" in page
    assert "How far to trust the voice labels" in page and "not measurable: no human-labelled test clips" in page
    assert "const FEW_SPEAKERS = 5;" in page and "r.test_speakers < FEW_SPEAKERS" in page
    assert 'class="so"' in page and "state.sureOnly = c.checked" in page and "${sureToggle()}" in page
    assert "emo.voice_confident_at == null) { t.neutral = true; t.unsure = true; }" in page  # topOf
    assert "sureHtml(w.emotion, segLang(g), data)" in page and "sureHtml(g.emotion, segLang(g), data)" in page
    assert 'class="sure">sure ${pct(ge.voice_confident_at)}' in page and "sureCount(segs.filter(" in page
