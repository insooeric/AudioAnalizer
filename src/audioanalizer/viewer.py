"""An offline HTML view of an analysis JSON: the emotion of each speaker, segment and word.

``audioanalizer view out.json`` writes ``out.html`` beside it: one file, no network, the JSON
inside it. It shows the recording's and each speaker's voice emotion mix and transcript
emotions (and the two combined, where the analysis has them), an emotion timeline per
speaker, and the transcript with each word coloured by its most probable emotion (combined,
voice or text); hovering a word lists every label's probability. With "leave neutral out" (the
default) a word or segment whose most probable label is neutral stays uncoloured, unless its
strongest other label reaches 25 %: then that one is shown faintly, dotted (dashed on the
timeline), and "who is speaking now" reads "neutral 45%, then sadness 37%".

Trust (schema 0.9.0, when the voice model ships tested thresholds): a panel lists each language
heard with the model's figures on its human-labelled tests (top-label accuracy; at the 95 % and
85 % thresholds, how often its labels were right and on how many clips), or "not measurable".
Segments whose voice label reaches their language's threshold carry a "sure" mark, tips say
sure or not, and "only sure voice labels" (voice source) colours only those stretches.

Listening: with the audio (``--audio``, the analysed file next to the JSON, or opened from the
page) the emotion timeline's panel holds the player (play / pause, time, who is speaking now
and their emotion, speed) and the timeline is its position bar: a click on a lane or a word
plays from there, a drag along the lanes moves through the recording, a segment's button plays
that segment, a speaker's plays only their segments one after another. The word and segment
being spoken are outlined, and the transcript, in a box of its own that fits under the timeline
on one screen, scrolls to them without moving the page. Space plays or pauses, the arrows skip
5 s. Another JSON can be opened from the page itself.
"""

from __future__ import annotations

import json
from pathlib import Path

_TOKEN_DATA = "/*__AA_DATA__*/null"
_TOKEN_AUDIO = "__AA_AUDIO__"


def render(data: dict, audio_src: str | None = None) -> str:
    """The page for one analysis (its JSON as a dict); `audio_src` a URL the page plays from."""
    # every "<" as its JSON escape, so no "</script>" or "<!--" in a transcript ends the script
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    audio = json.dumps(audio_src or "").replace("<", "\\u003c")
    return _PAGE.replace(f'"{_TOKEN_AUDIO}"', audio).replace(_TOKEN_DATA, blob)


def write(json_path: Path, out: Path | None = None, audio: Path | None = None) -> Path:
    """Write the page for `json_path` (default: the same name with .html) and return its path.
    The audio is `audio`, else the analysed file's name beside the JSON when it is there."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    out = Path(out) if out else Path(json_path).with_suffix(".html")
    if audio is None:
        name = (data.get("input") or {}).get("file_name")
        guess = Path(json_path).parent / name if name else None
        audio = guess if guess is not None and guess.is_file() else None
    src = None
    if audio is not None:
        a = Path(audio).resolve()
        try:
            src = a.relative_to(out.resolve().parent).as_posix()
        except ValueError:
            src = a.as_uri()
    out.write_text(render(data, src), encoding="utf-8")
    return out


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AudioAnalizer - emotion view</title>
<style>
:root {
  --bg: #f7f7f5; --panel: #ffffff; --ink: #1d1d1f; --ink2: #55565b; --ink3: #8a8b90; --line: #e3e3e0;
  --accent: #2f6fde; --shadow: 0 1px 2px rgba(0,0,0,.06), 0 2px 8px rgba(0,0,0,.04);
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #151517; --panel: #1e1f22; --ink: #ececee; --ink2: #b4b5ba; --ink3: #7d7e84; --line: #2e2f33;
          --accent: #6b9cff; --shadow: none; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.5 system-ui, -apple-system, "Segoe UI",
       "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", "Noto Sans CJK", sans-serif; }
header { padding: 18px 28px 10px; display: flex; flex-wrap: wrap; gap: 6px 24px; align-items: baseline; }
header h1 { font-size: 20px; margin: 0; font-weight: 650; }
header .meta { color: var(--ink2); font-size: 13px; }
header .open { font-size: 13px; color: var(--ink2); }
main { padding: 0 28px 40px; display: grid; gap: 18px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; box-shadow: var(--shadow); }
.panel h2 { font-size: 15px; margin: 0 0 12px; font-weight: 650; }
.panel h2 small { color: var(--ink3); font-weight: 400; margin-left: 6px; }
.panel h3.sub { font-size: 13px; margin: 16px 0 8px; font-weight: 650; }
.panel h3.sub small { display: block; color: var(--ink3); font-weight: 400; font-size: 11.5px; margin-top: 2px; }
.row { display: flex; flex-wrap: wrap; gap: 18px; }
.overview { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }
@media (max-width: 860px) { .overview { grid-template-columns: 1fr; } }
.mix { display: flex; gap: 16px; align-items: center; }
.legend { display: grid; gap: 3px; font-size: 13px; min-width: 150px; }
.legend div { display: flex; align-items: center; gap: 8px; }
.sw { width: 10px; height: 10px; border-radius: 3px; flex: none; }
.legend .v { margin-left: auto; color: var(--ink2); font-variant-numeric: tabular-nums; }
.bars { display: grid; gap: 5px; font-size: 13px; }
.bar { display: grid; grid-template-columns: 110px 1fr 52px; align-items: center; gap: 8px; }
.bar .track { height: 8px; background: var(--line); border-radius: 4px; overflow: hidden; }
.bar .fill { height: 100%; border-radius: 4px; }
.bar .v { text-align: right; color: var(--ink2); font-variant-numeric: tabular-nums; }
.spk-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 14px; }
.spk { border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }
.spk h3 { margin: 0 0 4px; font-size: 14px; display: flex; gap: 8px; align-items: center; }
.spk .facts { color: var(--ink2); font-size: 12px; margin-bottom: 10px; }
.tag { display: inline-block; padding: 0 7px; border-radius: 10px; font-size: 12px; border: 1px solid var(--line); color: var(--ink2); }
.controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 13px; color: var(--ink2); margin-bottom: 10px; }
.controls label { display: inline-flex; gap: 5px; align-items: center; cursor: pointer; }
.seg-btn { border: 1px solid var(--line); background: transparent; color: var(--ink2); padding: 3px 10px; border-radius: 14px; cursor: pointer; font: inherit; }
.seg-btn.on { background: var(--accent); border-color: var(--accent); color: #fff; }
.timeline { position: relative; }
.lane { display: grid; grid-template-columns: 76px 1fr; align-items: center; gap: 8px; margin: 4px 0; }
.lane .name { font-size: 12px; color: var(--ink2); text-align: right; }
.lane svg { width: 100%; height: 22px; display: block; }
.axis { display: grid; grid-template-columns: 76px 1fr; gap: 8px; font-size: 11px; color: var(--ink3); }
.axis div:last-child { display: flex; justify-content: space-between; }
.transcript { display: grid; gap: 10px; }
.seg { display: grid; grid-template-columns: 76px 1fr; gap: 10px; padding: 6px 4px; border-radius: 8px; }
.seg.hit { background: color-mix(in srgb, var(--accent) 10%, transparent); }
.seg .who { font-size: 12px; color: var(--ink2); text-align: right; padding-top: 2px; }
.seg .who b { display: block; color: var(--ink); font-weight: 600; }
.seg .body { line-height: 1.9; }
.seg .segemo { font-size: 12px; color: var(--ink3); margin-top: 2px; }
.w { border-radius: 4px; padding: 1px 1px; cursor: pointer; }
.w:hover { outline: 2px solid var(--accent); }
.w.emph { font-weight: 700; }
.dl { margin-top: 8px; border-top: 1px solid var(--line); padding-top: 6px; }
.dl h4 { margin: 0 0 4px; }
.dl .dr { display: grid; grid-template-columns: 84px 1fr; gap: 8px; line-height: 1.6; }
.dl .dr span:first-child { color: var(--ink3); }
.w.playing { outline: 2px solid var(--accent); }
#tip { position: fixed; z-index: 10; pointer-events: none; background: var(--panel); color: var(--ink); border: 1px solid var(--line);
       border-radius: 10px; padding: 10px 12px; box-shadow: 0 6px 24px rgba(0,0,0,.18); font-size: 12px; display: none; max-width: min(980px, calc(100vw - 16px)); }
#tip .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
#tip h4 { margin: 0 0 4px; font-size: 12px; color: var(--ink2); font-weight: 600; }
#tip .t { font-size: 14px; font-weight: 650; margin-bottom: 6px; }
#tip .p { display: grid; grid-template-columns: 92px 64px 40px; gap: 6px; align-items: center; line-height: 1.6; }
#tip .p .track { height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
#tip .p .fill { height: 100%; }
#tip .p .v { text-align: right; font-variant-numeric: tabular-nums; color: var(--ink2); }
#tip .over { font-weight: 650; }
.tscroll { overflow-x: auto; }
table.sel { width: 100%; border-collapse: collapse; font-size: 12.5px; }
table.sel th { text-align: left; color: var(--ink3); font-weight: 600; padding: 3px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
table.sel td { padding: 4px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
table.sel .n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.sel .nm { color: var(--ink3); }
table.sel .v, .note .v { color: var(--ink3); }
.sure { display: inline-block; padding: 0 6px; border-radius: 8px; font-size: 11px; line-height: 1.5; color: #fff; background: #3c8d5a; }
.note { color: var(--ink3); font-size: 12px; margin-top: 8px; }
.empty { color: var(--ink3); }
header .opens { margin-left: auto; display: flex; flex-wrap: wrap; gap: 6px 18px; }
/* the player: in the timeline's panel (render moves it there), else under the page's panels */
#player { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; padding: 7px 12px; margin: 0 0 12px;
          border: 1px solid var(--line); border-radius: 10px; background: var(--panel); font-size: 13px; color: var(--ink2); }
#phome > #player { margin: 0 28px 28px; }
#player[hidden] { display: none; }
#pp { width: 32px; height: 32px; border-radius: 50%; border: none; background: var(--accent); color: #fff; font-size: 13px;
      cursor: pointer; flex: none; }
#ptime { font-variant-numeric: tabular-nums; min-width: 92px; }
#pnow { display: inline-flex; align-items: center; gap: 6px; flex: 1 1 240px; color: var(--ink); }
#pmsg { color: #c0392b; }
#player select { font: inherit; color: inherit; background: transparent; border: 1px solid var(--line); border-radius: 6px; padding: 1px 4px; }
.segplay { display: block; margin: 4px 0 0 auto; width: 24px; height: 24px; padding: 0; border-radius: 50%; border: 1px solid var(--line);
           background: transparent; color: var(--ink2); font-size: 10px; cursor: pointer; }
.segplay:hover { border-color: var(--accent); color: var(--accent); }
.spk .listen-btn { margin-top: 10px; }
.seg.now { background: color-mix(in srgb, var(--accent) 14%, transparent); }
.playhead { position: absolute; top: 0; bottom: 16px; width: 2px; margin-left: -1px; background: var(--accent); pointer-events: none;
            left: calc(84px + (100% - 84px) * var(--f, 0)); display: none; }
.playhead::before { content: ""; position: absolute; top: -5px; left: -4px; width: 10px; height: 10px; border-radius: 50%;
                    background: var(--accent); }
.listen .playhead { display: block; }
.listen .timeline { cursor: pointer; user-select: none; touch-action: pan-y; }
.listen .timeline:focus-visible { outline: 2px solid var(--accent); outline-offset: 4px; border-radius: 4px; }
/* the transcript scrolls in its own box, so following the speech moves only the transcript */
.tbox { overflow-y: auto; overscroll-behavior: contain; scrollbar-gutter: stable; max-height: 70vh; padding-right: 4px; }
/* its scrollbar: a thin rounded thumb in the page's greys, no track or arrows; the accent while dragged */
.tbox::-webkit-scrollbar { width: 10px; }
.tbox::-webkit-scrollbar-track, .tbox::-webkit-scrollbar-corner { background: transparent; }
.tbox::-webkit-scrollbar-button { display: none; height: 0; }
.tbox::-webkit-scrollbar-thumb { background: color-mix(in srgb, var(--ink3) 38%, transparent); border-radius: 10px;
                                 border: 3px solid transparent; background-clip: padding-box; min-height: 40px; }
.tbox::-webkit-scrollbar-thumb:hover { background-color: color-mix(in srgb, var(--ink3) 70%, transparent); }
.tbox::-webkit-scrollbar-thumb:active { background-color: var(--accent); }
@supports not selector(::-webkit-scrollbar) {
  .tbox { scrollbar-width: thin; scrollbar-color: color-mix(in srgb, var(--ink3) 45%, transparent) transparent; }
}
</style>
</head>
<body>
<header>
  <h1 id="title">Emotion view</h1>
  <span class="meta" id="meta"></span>
  <span class="opens">
    <label class="open">Open audio <input type="file" id="afile" accept="audio/*,video/*"></label>
    <label class="open">Open another JSON <input type="file" id="file" accept=".json,application/json"></label>
  </span>
</header>
<main id="main"></main>
<div id="tip"></div>
<audio id="audio" preload="metadata"></audio>
<div id="phome"><div id="player" hidden>
  <button id="pp" type="button" aria-label="Play">&#9654;</button>
  <span id="ptime">0:00 / 0:00</span>
  <span id="pnow"></span>
  <label>speed <select id="prate"><option>0.75</option><option selected>1</option><option>1.25</option><option>1.5</option><option>2</option></select></label>
  <label><input type="checkbox" id="pfollow" checked> follow the transcript</label>
  <span id="pqueue"></span>
  <span id="pmsg"></span>
</div></div>
<script id="aa-data" type="application/json">/*__AA_DATA__*/null</script>
<script>
"use strict";
const AUDIO_SRC = "__AA_AUDIO__";
// emotion colours: one per meaning, the same in every chart; the label is always written beside it
const COLORS = {
  anger: "#d64541", disgust: "#5f8f3a", fear: "#8257c9", happiness: "#e0a400", joy: "#e0a400",
  enthusiasm: "#ef7d22", sadness: "#3d7cc9", surprise: "#17a2a2", neutral: "#9a9ca3", other: "#b07aa1"
};
// GoEmotions labels -> the Ekman group whose colour they take (the GoEmotions paper's mapping)
const GROUP = {
  anger: "anger", annoyance: "anger", disapproval: "anger", disgust: "disgust", fear: "fear", nervousness: "fear",
  joy: "joy", amusement: "joy", approval: "joy", excitement: "joy", gratitude: "joy", love: "joy", optimism: "joy",
  relief: "joy", pride: "joy", admiration: "joy", desire: "joy", caring: "joy", sadness: "sadness",
  disappointment: "sadness", embarrassment: "sadness", grief: "sadness", remorse: "sadness", surprise: "surprise",
  realization: "surprise", confusion: "surprise", curiosity: "surprise", neutral: "neutral",
  happiness: "happiness", enthusiasm: "enthusiasm", calm: "neutral", angry: "anger", sad: "sadness", happy: "joy",
  fearful: "fear", disgusted: "disgust", surprised: "surprise"
};
const color = (lab) => COLORS[lab] || COLORS[GROUP[lab]] || COLORS.other;
const NO_SPACE = new Set(["zh", "ja", "th", "lo", "my", "km", "yue", "bo"]);
// source: fine, combined, voice or text; sureOnly: with the voice source, colour only the stretches whose voice label
// reaches its language's tested threshold (emotion.voice_confident_at)
const state = { source: null, hideNeutral: true, sureOnly: false, data: null };
const hasCombined = (data) => !!(data.emotion && (data.emotion.combined_labels || []).length);
const hasSel = (data) => !!(data && data.emotion && (data.emotion.voice_selective || []).length);
const hasFine = (data) => !!(data.emotion && (data.emotion.fine_labels || []).length);
const SRC_NAME = { fine: "detailed", combined: "combined", voice: "voice", text: "text" };
// fine labels: each one's family (emotion.fine_family); a stretch shows its top family's top fine label
function familyOf(lab) { return ((state.data && state.data.emotion && state.data.emotion.fine_family) || {})[lab] || lab; }
function families(d) { const out = {}; for (const [k, v] of Object.entries(d || {})) { const f = familyOf(k); out[f] = (out[f] || 0) + v; } return out; }
function bestIn(d, fam) { let best = null; for (const [k, v] of Object.entries(d || {})) if (familyOf(k) === fam && (!best || v > best[1])) best = [k, v]; return best; }

function esc(s) { return String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c])); }
function pct(p, d = 0) { return (100 * p).toFixed(d) + "%"; }
function clock(t) { t = Math.max(0, t); const m = Math.floor(t / 60), s = Math.floor(t % 60); return m + ":" + String(s).padStart(2, "0"); }
function cap(s) { return s ? s[0].toUpperCase() + s.slice(1) : s; }
function modelName(m) { return String(m || "").split(/[\\/]/).filter(Boolean).pop() || m; }  // a folder: its name only
function sorted(d) { return Object.entries(d || {}).sort((a, b) => b[1] - a[1]); }

function donut(mix, size = 132) {
  const w = 18, r = size / 2 - w / 2 - 2, c = size / 2, entries = sorted(mix).filter(e => e[1] > 0);  // the ring 2 px inside the box
  let a0 = -Math.PI / 2, out = "";
  const tot = entries.reduce((s, e) => s + e[1], 0) || 1;
  for (const [lab, v] of entries) {
    const a1 = a0 + 2 * Math.PI * v / tot, gap = entries.length > 1 ? 0.012 : 0;
    const p = (a) => [c + r * Math.cos(a), c + r * Math.sin(a)];
    const [x0, y0] = p(a0 + gap), [x1, y1] = p(a1 - gap), large = a1 - a0 > Math.PI ? 1 : 0;
    if (entries.length === 1) out += `<circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="${color(lab)}" stroke-width="${w}"><title>${esc(lab)} ${pct(v, 1)}</title></circle>`;
    else out += `<path d="M${x0},${y0} A${r},${r} 0 ${large} 1 ${x1},${y1}" fill="none" stroke="${color(lab)}" stroke-width="${w}"><title>${esc(lab)} ${pct(v, 1)}</title></path>`;
    a0 = a1;
  }
  const top = entries[0];
  const mid = top ? `<text x="${c}" y="${c - 2}" text-anchor="middle" font-size="18" font-weight="650" fill="currentColor">${pct(top[1])}</text>
    <text x="${c}" y="${c + 15}" text-anchor="middle" font-size="11" fill="currentColor" opacity=".65">${esc(cap(top[0]))}</text>` : "";
  return `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" role="img" aria-label="voice emotion mix">${out}${mid}</svg>`;
}
function legend(mix, n = 9) {
  return `<div class="legend">` + sorted(mix).slice(0, n).map(([lab, v]) =>
    `<div><span class="sw" style="background:${color(lab)}"></span>${esc(cap(lab))}<span class="v">${pct(v, 1)}</span></div>`).join("") + `</div>`;
}
function bars(d, n = 6, fmt = (v) => v.toFixed(3), scale = null) {
  const e = sorted(d).slice(0, n), mx = scale || Math.max(...e.map(x => x[1]), 1e-9);
  return `<div class="bars">` + e.map(([lab, v]) => `<div class="bar"><span>${esc(cap(lab))}</span>
    <div class="track"><div class="fill" style="width:${Math.min(100, 100 * v / mx)}%;background:${color(lab)}"></div></div>
    <span class="v">${fmt(v)}</span></div>`).join("") + `</div>`;
}
function dropNeutral(d) {
  if (!d || !state.hideNeutral) return d;
  const out = {}; let s = 0;
  for (const [k, v] of Object.entries(d)) if (GROUP[k] !== "neutral" && k !== "neutral") { out[k] = v; s += v; }
  return s > 0 ? out : d;
}
// a segment's line: its most probable label as it is (neutral too, whatever "leave neutral out" says), then,
// when that is neutral, the likeliest other one; otherwise its n likeliest labels
function noteOf(d, n) {
  const all = sorted(d), isN = (k) => (GROUP[k] || k) === "neutral", fmt = ([k, v]) => `${esc(k)} ${pct(v)}`;
  if (!all.length) return "";
  if (!isN(all[0][0])) return all.filter(e => !isN(e[0])).slice(0, n).map(fmt).join(", ");
  const other = all.find(e => !isN(e[0]));
  return `<b>${fmt(all[0])}</b>` + (other ? `, then ${fmt(other)}` : "");
}
function renorm(d) { const s = Object.values(d || {}).reduce((a, b) => a + b, 0); if (!s) return d; const o = {}; for (const k in d) o[k] = d[k] / s; return o; }

// "leave neutral out": where neutral is the most probable label, the strongest other one is shown faintly (with a
// dotted line) from this probability up; under it the word or segment stays uncoloured
const SECOND_MIN = 0.25;
// the word's (or segment's) shown emotion: its most probable label of the chosen source, neutral left uncoloured,
// or (second: true) the strongest other label after a neutral top (over / overP: that neutral). Detailed (fine):
// the same over the families, then the family's most probable fine label (family: the family, p its probability)
function topOf(emo) {
  if (!emo) return null;
  const fine = state.source === "fine", d = fine ? (emo.fine ? families(emo.fine) : null) : emo[state.source];
  if (!d) return null;
  const e = sorted(d);
  if (!e.length) return null;
  const nonNeutral = e.filter(x => (GROUP[x[0]] || x[0]) !== "neutral");
  const top = e[0];
  let t = { label: top[0], p: top[1], neutral: false };
  if ((GROUP[top[0]] || top[0]) === "neutral") {
    if (!nonNeutral.length) t = { label: top[0], p: top[1], neutral: true };
    else if (state.hideNeutral) {
      const o = nonNeutral[0];
      t = o[1] >= SECOND_MIN ? { label: o[0], p: o[1], neutral: false, second: true, over: top[0], overP: top[1] }
                             : { label: top[0], p: top[1], neutral: true };
    }
  }
  if (fine) { const b = bestIn(emo.fine, t.label); if (b && b[0] !== t.label) { t.family = t.label; t.label = b[0]; } }
  // "only sure voice labels": below its language's threshold the stretch stays uncoloured, and is read out as not sure
  if (state.sureOnly && state.source === "voice" && emo.voice_confident_at == null) { t.neutral = true; t.unsure = true; }
  return t;
}
const alphaHex = (a) => Math.round(a * 255).toString(16).padStart(2, "0");
function wordStyle(emo) {
  const t = topOf(emo);
  if (!t || t.neutral) return "";
  const c = color(t.label);
  // second after neutral: fainter than any top (0.07-0.16 against 0.08-0.55), and dotted underneath
  if (t.second) return `background:${c}${alphaHex(0.07 + 0.09 * Math.min(1, (t.p - SECOND_MIN) / SECOND_MIN))};` +
    `text-decoration:underline dotted ${c};text-decoration-thickness:2px;text-underline-offset:4px;`;
  // softmax sources (voice, combined: 7 labels, 0.14 even) from that floor; text sigmoids as they are
  const a = state.source !== "text" ? Math.min(1, Math.max(0.15, (t.p - 0.14) / 0.86)) : Math.min(1, Math.max(0.15, t.p));
  return `background:${c}${alphaHex(a * 0.55)};`;
}
// how the shown emotion is read out ("who is speaking now", the colour notes)
function topText(t) {
  if (!t) return "";
  const one = t.family ? `${esc(t.label)} (${esc(t.family)} ${pct(t.p)})` : `${esc(t.label)} ${pct(t.p)}`;
  const said = t.second ? `${esc(t.over)} ${pct(t.overP)}, then ${one}` : one;
  return t.unsure ? `${said} <span class="v">(not sure)</span>` : said;
}
// a segment's detailed line: its top family's top fine label, and after a neutral top the likeliest other one
function fineNote(d) {
  const fam = sorted(families(d)), isN = (k) => (GROUP[k] || k) === "neutral";
  if (!fam.length) return "";
  const lab = ([f, v]) => { const b = bestIn(d, f); return b && b[0] !== f ? `${esc(b[0])} (${esc(f)} ${pct(v)})` : `${esc(f)} ${pct(v)}`; };
  if (!isN(fam[0][0])) return lab(fam[0]);
  const other = fam.find(e => !isN(e[0]));
  return `<b>${lab(fam[0])}</b>` + (other ? `, then ${lab(other)}` : "");
}
const secondNote = () => state.hideNeutral ? `; faint and dotted: neutral first, this one second at ${pct(SECOND_MIN)} or more` : "";

const hasText = (data) => !!(data.emotion && data.emotion.text_method);
const hasEmph = (data) => (data.segments || []).some(g => (g.words || []).some(w => w.delivery && w.delivery.is_emphasized));
// a word's delivery (words[].delivery, schema 0.8.0): how it was said against the speaker's own words
function deliveryHtml(d) {
  if (!d) return "";
  const has = (v) => v !== null && v !== undefined;
  const sgn = (v, n = 1) => (v > 0 ? "+" : "") + v.toFixed(n);
  const z = (v) => has(v) ? ` <span class="v">(z ${sgn(v)})</span>` : "";
  const rows = [];
  if (has(d.intensity_rel_db)) rows.push(["Loudness", `${sgn(d.intensity_rel_db)} dB against their usual`, d.intensity_z]);
  if (has(d.f0_peak_rel_semitones)) rows.push(["Pitch", `${sgn(d.f0_peak_rel_semitones)} semitones against their usual` +
    (has(d.f0_movement_semitones) ? `, moves ${sgn(d.f0_movement_semitones)} inside the word` : ""), d.f0_z]);
  if (has(d.tilt_z)) rows.push(["Sharpness", d.tilt_z > 0 ? "brighter, more pressed than their other words"
    : "softer, less pressed than their other words", d.tilt_z]);
  if (has(d.duration_ratio)) rows.push(["Length", `${d.duration_ratio.toFixed(2)} x their usual for a word this long`, d.duration_z]);
  if (!rows.length) return "";
  const g = d.own_group && (has(d.own_group.intensity_z) || has(d.own_group.f0_z))
    ? `<div class="note">Against the ${esc(d.own_group.group)} accent group: ` +
      [has(d.own_group.intensity_z) ? `loudness z ${sgn(d.own_group.intensity_z)}` : "",
       has(d.own_group.f0_z) ? `pitch z ${sgn(d.own_group.f0_z)}` : ""].filter(Boolean).join(", ") + `</div>` : "";
  return `<div class="dl"><h4>How the word was said${d.is_emphasized ? " &middot; <b>emphasised</b>" : ""}` +
    `${has(d.emphasis_index) ? ` <span class="v">(emphasis ${sgn(d.emphasis_index)})</span>` : ""}</h4>` +
    rows.map(([k, t, zz]) => `<div class="dr"><span>${k}</span><span>${esc(t)}${z(zz)}</span></div>`).join("") + g + `</div>`;
}
// the voice model's tested figures per language (emotion.voice_selective, schema 0.9.0)
const langKey = (code) => code ? String(code).replace("_", "-").split("-")[0].toLowerCase() : null;
function selRow(data, lang) { const l = langKey(lang); return ((data.emotion || {}).voice_selective || []).find(r => r.language === l) || null; }
const has = (v) => v !== null && v !== undefined;
function selCell(r, p) {  // p: "95" or "85"
  if (!has(r["threshold_" + p])) return `<span class="v">never reached on the tests</span>`;
  const cv = has(r["coverage_" + p]) ? `${pct(r["precision_" + p], 1)} right on ${pct(r["coverage_" + p])} of the clips` : "";
  return `top &ge; ${pct(r["threshold_" + p])}${cv ? `: ${cv}` : ""}`;
}
const FEW_SPEAKERS = 5;  // under this many test speakers a language's figures are rough
function selectiveHtml(data) {
  const emo = data.emotion || {}, rows = emo.voice_selective || [];
  if (!rows.length) return "";
  const tgt = (r) => r.tier === "A" ? "95%" : r.tier === "B" ? "85%" : "-";
  const body = rows.map(r => `<tr><td><b>${esc(r.language)}</b></td><td class="n">${r.seconds.toFixed(0)} s</td>
    <td>${r.tier ? `${esc(r.tier)} <span class="v">(goal ${tgt(r)})</span>` : "-"}</td>` +
    (r.measured ? `<td class="n">${r.test_clips ?? "-"}${has(r.test_speakers) ? ` <span class="v">(${r.test_speakers} speakers${r.test_speakers < FEW_SPEAKERS ? ": rough" : ""})</span>` : ""}</td>
      <td class="n">${has(r.test_top1) ? pct(r.test_top1, 1) : "-"}</td>
      <td>${selCell(r, "95")}</td><td>${selCell(r, "85")}</td>`
      : `<td colspan="4" class="nm">not measurable: no human-labelled test clips in this language; its labels are shown, never marked sure</td>`) +
    `</tr>`).join("");
  return `<section class="panel"><h2>How far to trust the voice labels<small>each language heard here, on the voice model's own human-labelled tests</small></h2>
    <div class="tscroll"><table class="sel"><thead><tr><th>Language</th><th class="n">Heard here</th><th>Tier</th><th class="n">Test clips</th>
    <th class="n">Top label right</th><th>Sure for 95%</th><th>Sure for 85%</th></tr></thead><tbody>${body}</tbody></table></div>
    <div class="note">"Sure for 95%": the lowest top probability at which the voice labels were 95% right on that language's tests. After it, the honest
    check: the threshold fitted on half the test speakers and tried on the other half (both ways), how often the labels over it were right and on how many
    clips. Stretches over a threshold are marked <span class="sure">sure</span> in the transcript, and "only sure voice labels" colours only them. The tests
    are mostly acted or elicited speech, so read these as upper bounds for conversation; with few test speakers they are rough.</div></section>`;
}
// a word's or segment's sure line in its tip
function sureHtml(emo, lang, data) {
  if (!hasSel(data) || !emo || !emo.voice) return "";
  const r = selRow(data, lang), c = emo.voice_confident_at, l = esc(langKey(lang) || "-");
  let msg;
  if (!r || !r.measured) msg = `Voice label: not measurable in ${l} (no human-labelled test clips)`;
  else if (has(c)) msg = `Voice label: <b>sure for ${pct(c)}</b> &middot; its top probability reaches ${l}'s ${pct(c)} threshold` +
    (has(r["threshold_" + Math.round(100 * c)]) ? ` (${pct(r["threshold_" + Math.round(100 * c)])})` : "");
  else msg = `Voice label: not sure &middot; below ${l}'s tested thresholds` +
    (has(r.threshold_85) ? ` (85%: top &ge; ${pct(r.threshold_85)})` : has(r.threshold_95) ? ` (95%: top &ge; ${pct(r.threshold_95)})` : "");
  return `<div class="note">${msg}</div>`;
}
function tipHtml(title, sub, emo, data, extra) {
  const thr = (data.emotion || {}).text_thresholds || {};
  const col = (name, d, isText) => {
    if (!d) return `<div><h4>${name}</h4><div class="empty">not computed</div></div>`;
    const e = sorted(d).slice(0, isText ? 10 : 12);
    return `<div><h4>${name}</h4>` + e.map(([lab, v]) => `<div class="p ${isText && thr[lab] !== undefined && v >= thr[lab] ? "over" : ""}">
      <span>${esc(cap(lab))}</span><div class="track"><div class="fill" style="width:${100 * v}%;background:${color(lab)}"></div></div>
      <span class="v">${pct(v, v < 0.1 ? 1 : 0)}</span></div>`).join("") + `</div>`;
  };
  const cols = [hasFine(data) ? col("Detailed (15 labels, sums to 100%)", emo && emo.fine, false) : "",
    hasCombined(data) ? col("Combined (voice + text, sums to 100%)", emo && emo.combined, false) : "",
    col("Voice (softmax, sums to 100%)", emo && emo.voice, false),
    hasText(data) ? col("Text (each label's own probability)", emo && emo.text, true) : ""]
    .filter(Boolean);
  return `<div class="t">${esc(title)}</div><div class="note" style="margin:0 0 8px">${esc(sub)}</div>
    <div class="cols" style="grid-template-columns:repeat(${cols.length}, 1fr)">${cols.join("")}</div>${extra || ""}`;
}
const tip = document.getElementById("tip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 16;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 16;
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
}
function hideTip() { tip.style.display = "none"; }

function render(data) {
  state.data = data;
  const inp = data.input || {}, emo = data.emotion, segs = (data.transcript || {}).segments || [];
  const spks = data.speakers || [], dur = inp.duration_sec || Math.max(1, ...segs.map(s => s.end_sec));
  const pipe = ((data.analysis || {}).pipeline) || {};
  document.getElementById("title").textContent = inp.file_name || "Emotion view";
  const langs = Object.entries((data.language || {}).distribution || {}).sort((a, b) => b[1] - a[1]).slice(0, 4)
    .map(([l, v]) => `${l} ${pct(v)}`).join(", ");
  document.getElementById("meta").innerHTML = [clock(dur) + " long", spks.length + " speakers", langs,
    pipe.emotion ? "voice: " + esc(modelName(pipe.emotion.model)) : null,
    pipe.text_emotion ? "text: " + esc(modelName(pipe.text_emotion.model)) : null]
    .filter(Boolean).join(" &middot; ");
  const main = document.getElementById("main");
  document.getElementById("phome").appendChild(playerEl);  // out of <main> before it is rewritten; back in below
  if (!emo) { main.innerHTML = `<div class="panel empty">This analysis has no emotion block (the emotion stage did not run).</div>`; return; }
  if (!state.source || (state.source === "combined" && !hasCombined(data)) || (state.source === "fine" && !hasFine(data)))
    state.source = hasFine(data) ? "fine" : hasCombined(data) ? "combined" : "voice";
  const fineMix = emo.fine_mix ? (state.hideNeutral ? renorm(dropNeutral(emo.fine_mix)) : emo.fine_mix) : null;
  const voiceMix = emo.voice_mix ? (state.hideNeutral ? renorm(dropNeutral(emo.voice_mix)) : emo.voice_mix) : null;
  const textMix = emo.text_mix ? (state.hideNeutral ? renorm(dropNeutral(emo.text_mix)) : emo.text_mix) : null;
  const bothMix = emo.combined_mix ? (state.hideNeutral ? renorm(dropNeutral(emo.combined_mix)) : emo.combined_mix) : null;
  const neutralNote = state.hideNeutral ? " (neutral left out)" : "";
  let html = `<section class="overview">
    ${bothMix ? `<div class="panel"><h2>Voice and text combined<small>whole recording, by speech time${neutralNote}</small></h2>
      <div class="mix">${donut(bothMix)}${legend(bothMix)}</div>
      <div class="note">Most probable overall: <b>${esc(cap(emo.combined_top))}</b> &middot; Ekman's six emotions and neutral</div>
      ${fineMix ? `<h3 class="sub">Fifteen finer labels<small>each family split by the words, the speaker's arousal and laughter</small></h3>
        ${bars(fineMix, 6, v => pct(v, 1))}<div class="note">Most probable overall: <b>${esc(cap(emo.fine_top))}</b></div>` : ""}</div>` : ""}
    <div class="panel"><h2>Voice emotion mix<small>whole recording, by speech time${neutralNote}</small></h2>
      ${voiceMix ? `<div class="mix">${donut(voiceMix)}${legend(voiceMix)}</div>` : `<div class="empty">no voice model ran</div>`}
      ${emo.voice_mix ? `<div class="note">Most probable overall: <b>${esc(cap(emo.voice_top))}</b> &middot; ${emo.voice_sec.toFixed(0)} s of speech heard</div>` : ""}</div>
    ${hasText(data) ? `<div class="panel"><h2>Transcript emotions<small>whole recording, normalised${neutralNote}</small></h2>
      ${textMix ? bars(textMix, 8, v => v.toFixed(3)) : `<div class="empty">no text model ran</div>`}
      ${emo.text_mix ? `<div class="note">Most probable overall: <b>${esc(cap(emo.text_top))}</b> &middot; ${emo.text_words} words</div>` : ""}</div>` : ""}
  </section>`;
  html += selectiveHtml(data);
  // speakers
  html += `<section class="panel"><h2>Speakers<small>each speaker's own mix</small></h2><div class="spk-grid">`;
  for (const s of spks) {
    const e = s.emotion || {}, aff = s.affect || {}, sent = (s.content || {}).sentiment;
    const vm = e.voice_mix ? (state.hideNeutral ? renorm(dropNeutral(e.voice_mix)) : e.voice_mix) : null;
    const tm = e.text_mix ? (state.hideNeutral ? renorm(dropNeutral(e.text_mix)) : e.text_mix) : null;
    const facts = [pct(s.speech_share || 0) + " of the time", (s.total_speech_sec || 0).toFixed(0) + " s",
      s.language && s.language.primary ? s.language.primary : null,
      aff.arousal_index_mean != null ? "arousal " + aff.arousal_index_mean.toFixed(2) : null,
      sent ? "sentiment: " + sorted(sent).slice(0, 1).map(([k, v]) => `${k} ${pct(v)}`).join("") : null,
      hasSel(data) ? sureCount(segs.filter(g => g.speaker_id === s.id)) : null].filter(Boolean).join(" &middot; ");
    html += `<div class="spk"><h3>${esc(s.label || s.id)} ${e.fine_top ? `<span class="tag" style="border-color:${color(e.fine_top)}">detailed: ${esc(e.fine_top)}</span>` : ""}
      ${e.combined_top ? `<span class="tag" style="border-color:${color(e.combined_top)}">combined: ${esc(e.combined_top)}</span>` : ""}
      ${e.voice_top ? `<span class="tag" style="border-color:${color(e.voice_top)}">voice: ${esc(e.voice_top)}</span>` : ""}
      ${e.text_top ? `<span class="tag" style="border-color:${color(e.text_top)}">text: ${esc(e.text_top)}</span>` : ""}</h3>
      <div class="facts">${facts}</div>
      ${vm ? `<div class="mix">${donut(vm, 112)}${legend(vm, 7)}</div>` : ""}
      ${tm ? `<div style="margin-top:10px">${bars(tm, 5)}</div>` : ""}
      ${hasAudio() && segs.some(g => g.speaker_id === s.id) ? `<button type="button" class="seg-btn listen-btn" data-spk="${esc(s.id)}">&#9654; Listen to ${esc(s.label || s.id)} only</button>` : ""}</div>`;
  }
  html += `</div></section>`;
  // timeline
  const scrub = hasAudio() ? ` role="slider" tabindex="0" aria-label="Position in the recording" aria-valuemin="0" aria-valuemax="${Math.round(dur)}"` : "";
  html += `<section class="panel" id="tlpanel"><h2>Emotion over time<small>each segment coloured by its most probable emotion${state.hideNeutral ? `; faint with a dashed edge: neutral first, this one second at ${pct(SECOND_MIN)} or more` : ""}</small></h2>
    <div class="controls">${sourceButtons()}${neutralToggle()}${sureToggle()}</div><div id="pslot"></div><div class="timeline"${scrub}>`;
  for (const s of spks) {
    let rects = "";
    segs.forEach((g, i) => {
      if (g.speaker_id !== s.id) return;
      const t = topOf(g.emotion), x = 100 * g.start_sec / dur, w = Math.max(0.15, 100 * (g.end_sec - g.start_sec) / dur);
      const fill = t && !t.neutral ? color(t.label) : "var(--line)";
      const op = !t || t.neutral ? 1 : t.second ? 0.22 : Math.max(0.35, t.p);
      const edge = t && t.second ? ` stroke="${fill}" stroke-width="1.5" stroke-dasharray="3 2"` : "";
      rects += `<rect data-seg="${i}" x="${x}%" y="2" width="${w}%" height="18" rx="2" fill="${fill}" fill-opacity="${op}"${edge}></rect>`;
    });
    html += `<div class="lane"><span class="name">${esc(s.label || s.id)}</span><svg preserveAspectRatio="none">${rects}</svg></div>`;
  }
  html += `<div class="axis"><div></div><div><span>0:00</span><span>${clock(dur / 4)}</span><span>${clock(dur / 2)}</span><span>${clock(3 * dur / 4)}</span><span>${clock(dur)}</span></div></div><div class="playhead" id="playhead"></div></div>
    ${hasAudio() ? `<div class="note">Click a lane to play from there; drag along the lanes to move through the recording.</div>` : ""}</section>`;
  // transcript
  html += `<section class="panel"><h2>Transcript<small>words coloured by their most probable emotion${secondNote()}${hasEmph(data) ? "; bold: said with emphasis" : ""}; hover for every label's probability and how the word was said${hasAudio() ? "; click a word to play from it, &#9654; plays one segment" : "; open the audio (top right) to listen"}</small></h2>
    <div class="controls">${sourceButtons()}${neutralToggle()}${sureToggle()}</div>
    <div class="tbox"><div class="transcript">`;
  segs.forEach((g, i) => {
    const sep = NO_SPACE.has((g.language || "").split("-")[0]) ? "" : " ";
    const words = (g.words || []).length ? g.words.map((w, j) =>
      `<span class="w${w.delivery && w.delivery.is_emphasized ? " emph" : ""}" data-seg="${i}" data-w="${j}" style="${wordStyle(w.emotion)}">${esc(w.text)}</span>`).join(sep) : esc(g.text);
    const ge = g.emotion || {};
    const segNote = [ge.fine ? "detailed: " + fineNote(ge.fine) : null,
      ge.combined ? "combined: " + noteOf(ge.combined, 2) : null, ge.voice ? "voice: " + noteOf(ge.voice, 2) + (has(ge.voice_confident_at) ? ` <span class="sure">sure ${pct(ge.voice_confident_at)}</span>` : "") : null,
      ge.text ? "text: " + noteOf(ge.text, 1) : null].filter(Boolean).join(" &middot; ");
    const play = hasAudio() ? `<button type="button" class="segplay" data-play="${i}" title="Play this segment" aria-label="Play this segment">&#9654;</button>` : "";
    html += `<div class="seg" id="seg-${i}"><div class="who"><b>${esc(g.speaker_id)}</b>${clock(g.start_sec)}${play}</div>
      <div><div class="body">${words}</div>${segNote ? `<div class="segemo" data-seg="${i}">${segNote}</div>` : ""}</div></div>`;
  });
  html += `</div></div><div class="note">${emo.fine_method ? `Detailed: ${esc(emo.fine_method)}. ` : ""}${emo.combined_method ? `Combined: ${esc(emo.combined_method)}. ` : ""}Voice: ${esc(emo.voice_method || "-")}.${emo.text_method ? ` Text: ${esc(emo.text_method)}.` : ""}
    Model probabilities, not judgements; ${hasText(data) ? "the models were trained on acted and written emotion"
      : "the voice model was trained on acted and elicited emotional speech and on meeting speech"}.${hasSel(data)
      ? ` <span class="sure">sure</span>: the voice label reaches its language's tested threshold (see "How far to trust the voice labels").` : ""}</div></section>`;
  main.innerHTML = html;
  document.getElementById("pslot").replaceWith(playerEl);
  sizeTranscript();
  state.dur = dur;
  state.order = segs.map((g, i) => i).sort((a, b) => segs[a].start_sec - segs[b].start_sec);
  wire(data);
  player.marked = []; player.last = null;  // so the first mark() fills "who is speaking now"
  tick();
}
function sourceButtons() {
  const both = state.data && hasCombined(state.data)
    ? `<button class="seg-btn ${state.source === "combined" ? "on" : ""}" data-src="combined">Combined</button>` : "";
  const fine = state.data && hasFine(state.data)
    ? `<button class="seg-btn ${state.source === "fine" ? "on" : ""}" data-src="fine" title="fifteen finer labels inside the combined seven">Detailed</button>` : "";
  const text = state.data && hasText(state.data)
    ? `<button class="seg-btn ${state.source === "text" ? "on" : ""}" data-src="text">Text</button>` : "";
  return `<span>Colour by</span>${fine}${both}<button class="seg-btn ${state.source === "voice" ? "on" : ""}" data-src="voice">Voice</button>
    ${text}`;
}
// with the voice source and the model's tested thresholds: colour only the sure stretches
function sureToggle() {
  return hasSel(state.data) && state.source === "voice"
    ? `<label title="only where the voice label reaches its language's tested 85% or 95% threshold"><input type="checkbox" class="so" ${state.sureOnly ? "checked" : ""}> only sure voice labels</label>` : "";
}
// "sure: 12 of 40 segments" (a voice label at its language's tested threshold)
function sureCount(gs) {
  const v = gs.filter(g => g.emotion && g.emotion.voice);
  return v.length ? `sure: ${v.filter(g => has(g.emotion.voice_confident_at)).length} of ${v.length} segments` : null;
}
function neutralToggle() { return `<label><input type="checkbox" class="hn" ${state.hideNeutral ? "checked" : ""}> leave neutral out</label>`; }

function wire(data) {
  const segs = data.transcript.segments;
  document.querySelectorAll(".seg-btn").forEach(b => b.onclick = () => { state.source = b.dataset.src; keep(() => render(data)); });
  document.querySelectorAll(".hn").forEach(c => c.onchange = () => { state.hideNeutral = c.checked; keep(() => render(data)); });
  document.querySelectorAll(".so").forEach(c => c.onchange = () => { state.sureOnly = c.checked; keep(() => render(data)); });
  const segLang = (g) => g.language || (data.language || {}).primary;
  const main = document.getElementById("main");
  main.onmousemove = (ev) => {
    const el = ev.target.closest("[data-seg]");
    if (!el) return hideTip();
    const g = segs[+el.dataset.seg];
    if (el.dataset.w !== undefined) {
      const w = g.words[+el.dataset.w];
      showTip(ev, tipHtml(w.text, `${g.speaker_id} · ${w.start_sec.toFixed(2)}-${w.end_sec.toFixed(2)} s · voice: a ${data.emotion.word_window_sec || "-"} s window around the word` +
        (hasText(data) ? `; text: the word with ${data.emotion.text_context_words ?? "-"} words either side` : ""), w.emotion, data, sureHtml(w.emotion, segLang(g), data) + deliveryHtml(w.delivery)));
    } else {
      showTip(ev, tipHtml(g.speaker_id + " · " + clock(g.start_sec) + "-" + clock(g.end_sec), g.text.length > 140 ? g.text.slice(0, 140) + "..." : g.text, g.emotion, data, sureHtml(g.emotion, segLang(g), data)));
    }
  };
  main.onmouseleave = hideTip;
  const tl = main.querySelector(".timeline");
  if (tl) tl.onpointerdown = (ev) => {  // the timeline is the position bar: a drag along it moves through the recording
    if (!hasAudio() || ev.button !== 0) return;
    const area = tl.querySelector(".lane svg");
    if (!area) return;
    const x0 = ev.clientX, was = !audio.paused;
    let moved = false;
    const at = (x) => { const r = area.getBoundingClientRect(); return state.dur * Math.min(1, Math.max(0, (x - r.left) / r.width)); };
    const move = (e) => {
      if (!moved && Math.abs(e.clientX - x0) < 4) return;
      if (!moved) { moved = true; player.ranges = null; showQueue(); hideTip(); }
      audio.currentTime = Math.min(at(e.clientX), Math.max(0, duration() - 0.05)); tick();
    };
    const up = () => {
      removeEventListener("pointermove", move); removeEventListener("pointerup", up); removeEventListener("pointercancel", up);
      if (moved) { player.noClick = true; setTimeout(() => { player.noClick = false; }, 0); if (was && audio.paused) audio.play(); }
    };
    addEventListener("pointermove", move); addEventListener("pointerup", up); addEventListener("pointercancel", up);
  };
  main.onclick = (ev) => {
    if (player.noClick) return;  // the end of a drag along the timeline
    const pb = ev.target.closest("[data-play]");
    if (pb) {  // one segment, then stop
      const g = segs[+pb.dataset.play];
      playRanges([{ s: g.start_sec, e: g.end_sec }], `${g.speaker_id} ${clock(g.start_sec)}-${clock(g.end_sec)}`);
      pb.blur(); return;
    }
    const sb = ev.target.closest("[data-spk]");
    if (sb) {  // every segment of one speaker, one after another
      const s = (data.speakers || []).find(x => x.id === sb.dataset.spk);
      playRanges(speakerRanges(segs, sb.dataset.spk), `${(s && s.label) || sb.dataset.spk} only`);
      sb.blur(); return;
    }
    const el = ev.target.closest("[data-seg]");
    if (!el) {  // a lane's empty part: from that moment
      const svg = ev.target.closest(".lane svg");
      if (svg && hasAudio()) { const r = svg.getBoundingClientRect(); playFrom(state.dur * (ev.clientX - r.left) / r.width); }
      return;
    }
    const g = segs[+el.dataset.seg];
    const t = el.dataset.w !== undefined ? g.words[+el.dataset.w].start_sec : g.start_sec;
    if (el.tagName === "rect") {
      const row = document.getElementById("seg-" + el.dataset.seg);
      document.querySelectorAll(".seg.hit").forEach(x => x.classList.remove("hit"));
      row.classList.add("hit"); showRow(row, true);
    }
    playFrom(t);
  };
  const box = main.querySelector(".tbox");
  if (box) for (const e of ["wheel", "touchmove", "keydown"]) box.addEventListener(e, () => { player.scrolled = performance.now(); }, { passive: true });
}
// the page and the transcript box stay where they were when a click re-renders <main>
function keep(fn) {
  const y = scrollY, b = document.querySelector(".tbox"), by = b ? b.scrollTop : 0;
  fn();
  const nb = document.querySelector(".tbox");
  if (nb) nb.scrollTop = by;
  scrollTo(0, y);
}
// the transcript box as tall as fits under the timeline's panel on one screen (at least 260 px)
function sizeTranscript() {
  const box = document.querySelector(".tbox"), tl = document.getElementById("tlpanel");
  if (!box) return;
  const tp = box.closest(".panel"), b = box.getBoundingClientRect(), p = tp.getBoundingClientRect();
  const rest = (b.top - p.top) + (p.bottom - b.bottom) + (tl ? tl.offsetHeight + 18 : 0) + 20;
  box.style.maxHeight = Math.max(260, innerHeight - rest) + "px";
}
addEventListener("resize", sizeTranscript);
// scroll the transcript box (never the page) so that `row` is a third of the way down it, if it is out of view
function showRow(row, always = false) {
  const box = row.closest(".tbox");
  if (!box) return;
  const b = box.getBoundingClientRect(), r = row.getBoundingClientRect();
  if (always || r.top < b.top + 4 || r.bottom > b.bottom - 4)
    box.scrollTo({ top: box.scrollTop + (r.top - b.top) - Math.max(8, (b.height - r.height) / 3), behavior: "smooth" });
}

// ---------------------------------------------------------------- listening
const audio = document.getElementById("audio"), playerEl = document.getElementById("player");
const player = { ranges: null, label: "", qi: 0, marked: [], last: "", follow: true, followed: -1, scrolled: -1e9, noClick: false };
function hasAudio() { return !!audio.getAttribute("src"); }
function setAudio(src) {
  audio.src = src; player.ranges = null;
  document.getElementById("pmsg").textContent = "";
  document.getElementById("player").hidden = false;
  document.body.classList.add("listen");
  if (state.data) keep(() => render(state.data));
}
function playFrom(t, ranges = null, label = "") {
  if (!hasAudio()) return;
  player.ranges = ranges; player.label = label; player.qi = 0;
  audio.currentTime = Math.max(0, t);
  const sk = audio.seekable;  // a web server without range requests (python -m http.server) lets nothing be skipped to
  if (audio.readyState >= 1 && t > 0.5 && !(sk.length && sk.end(sk.length - 1) > 0.5))
    document.getElementById("pmsg").textContent = "This server does not let the browser skip in the audio: open the HTML file itself, or the audio with Open audio.";
  const p = audio.play();
  if (p && p.catch) p.catch(e => { document.getElementById("pmsg").textContent = "The audio could not be played: " + e.message; });
  showQueue();
}
function playRanges(ranges, label) { if (ranges.length) playFrom(ranges[0].s, ranges, label); }
function speakerRanges(segs, id) {  // the speaker's segments in time order, those under 0.35 s apart joined
  const out = [];
  for (const g of segs.filter(x => x.speaker_id === id).sort((a, b) => a.start_sec - b.start_sec)) {
    const last = out[out.length - 1];
    if (last && g.start_sec - last.e < 0.35) last.e = Math.max(last.e, g.end_sec);
    else out.push({ s: g.start_sec, e: g.end_sec });
  }
  return out;
}
function showQueue() {
  const q = document.getElementById("pqueue");
  q.innerHTML = player.ranges ? `playing: <b>${esc(player.label)}</b> <button type="button" class="seg-btn" id="pall">play everything</button>` : "";
  const all = document.getElementById("pall");
  if (all) all.onclick = () => { player.ranges = null; showQueue(); all.blur(); };
}
function duration() { return isFinite(audio.duration) && audio.duration > 0 ? audio.duration : (state.dur || 0); }
function tick() {
  const t = audio.currentTime || 0, d = duration();
  const q = player.ranges;
  if (q && !audio.paused && !audio.seeking) {
    const r = q[player.qi];
    if (r && t >= r.e - 0.02) {
      player.qi += 1;
      const next = q[player.qi];
      if (next) audio.currentTime = next.s;
      else { audio.pause(); player.ranges = null; showQueue(); }
    }
  }
  const tt = `${clock(t)} / ${clock(d)}`;
  document.getElementById("ptime").textContent = tt;
  const ph = document.getElementById("playhead");
  if (ph && d) {
    ph.style.setProperty("--f", Math.min(1, t / d));
    const tl = ph.parentElement;
    if (tl.getAttribute("aria-valuetext") !== tt) { tl.setAttribute("aria-valuenow", Math.round(t)); tl.setAttribute("aria-valuetext", tt); }
  }
  mark(t);
  if (!audio.paused) requestAnimationFrame(tick);
}
// the segments being spoken at t and the word each is at: outlined, the transcript scrolled to them
function mark(t) {
  const data = state.data;
  if (!data || !hasAudio()) return;
  const segs = (data.transcript || {}).segments || [], act = [];
  for (const i of state.order || []) {
    const g = segs[i];
    if (g.start_sec > t) break;
    if (t < g.end_sec) act.push(i);
  }
  const words = act.map(i => {
    const ws = segs[i].words || [];
    let j = -1;
    for (let k = 0; k < ws.length && ws[k].start_sec <= t; k++) j = k;
    return j >= 0 && t <= ws[j].end_sec + 0.3 ? j : -1;
  });
  const key = act.map((i, n) => i + ":" + words[n]).join(",");
  if (key === player.last) return;
  player.last = key;
  for (const el of player.marked) el.classList.remove("now", "playing");
  player.marked = [];
  act.forEach((i, n) => {
    const row = document.getElementById("seg-" + i);
    if (row) { row.classList.add("now"); player.marked.push(row); }
    if (words[n] >= 0) {
      const w = document.querySelector(`.w[data-seg="${i}"][data-w="${words[n]}"]`);
      if (w) { w.classList.add("playing"); player.marked.push(w); }
    }
  });
  const now = document.getElementById("pnow");
  if (act.length) {
    const g = segs[act[act.length - 1]], top = topOf(g.emotion);
    const spk = (data.speakers || []).find(x => x.id === g.speaker_id);
    const lab = top ? `${SRC_NAME[state.source] || state.source}: ${topText(top)}` : "";
    now.innerHTML = `<span class="sw" style="background:${top && !top.neutral ? color(top.label) : "var(--line)"}${top && top.second ? ";opacity:.45" : ""}"></span><b>${esc((spk && spk.label) || g.speaker_id)}</b> ${lab}`;
    const cur = act[act.length - 1], row = document.getElementById("seg-" + cur);
    // a new segment: the transcript box scrolled to it once, unless the box was scrolled by hand in the last 4 s
    if (player.follow && !audio.paused && row && cur !== player.followed) {
      player.followed = cur;
      if (performance.now() - player.scrolled > 4000) showRow(row);
    }
  } else now.innerHTML = `<span class="sw" style="background:var(--line)"></span>no one speaking`;
}
document.getElementById("pp").onclick = (ev) => {
  if (audio.paused) { if (audio.ended) audio.currentTime = 0; audio.play(); } else audio.pause();
  ev.currentTarget.blur();
};
audio.addEventListener("play", () => { const b = document.getElementById("pp"); b.innerHTML = "&#10074;&#10074;"; b.setAttribute("aria-label", "Pause"); requestAnimationFrame(tick); });
audio.addEventListener("pause", () => { const b = document.getElementById("pp"); b.innerHTML = "&#9654;"; b.setAttribute("aria-label", "Play"); tick(); });
audio.addEventListener("ended", () => { player.ranges = null; showQueue(); });
for (const e of ["seeked", "loadedmetadata", "timeupdate"]) audio.addEventListener(e, () => { if (audio.paused) tick(); });
audio.addEventListener("error", () => {
  if (!hasAudio()) return;
  document.getElementById("pmsg").textContent = `The audio (${audio.getAttribute("src")}) could not be opened: use Open audio.`;
});
document.getElementById("prate").onchange = (ev) => { audio.playbackRate = +ev.target.value; };
document.getElementById("pfollow").onchange = (ev) => { player.follow = ev.target.checked; };
document.addEventListener("keydown", (ev) => {
  if (!hasAudio() || ev.target.closest("input, select, textarea, button")) return;
  if (ev.code === "Space") { ev.preventDefault(); document.getElementById("pp").click(); }
  else if (ev.code === "ArrowRight") { ev.preventDefault(); audio.currentTime = Math.min(duration(), audio.currentTime + 5); }
  else if (ev.code === "ArrowLeft") { ev.preventDefault(); audio.currentTime = Math.max(0, audio.currentTime - 5); }
});
document.getElementById("afile").onchange = (ev) => {
  const f = ev.target.files[0];
  if (f) setAudio(URL.createObjectURL(f));
};

document.getElementById("file").onchange = (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  f.text().then(t => render(JSON.parse(t))).catch(e => alert("Not an analysis JSON: " + e));
};
if (AUDIO_SRC) { audio.src = AUDIO_SRC; document.getElementById("player").hidden = false; document.body.classList.add("listen"); }
const embedded = JSON.parse(document.getElementById("aa-data").textContent);
if (embedded) render(embedded);
else document.getElementById("main").innerHTML = `<div class="panel empty">Open an analysis JSON (audioanalizer analyze ... -o out.json).</div>`;
</script>
</body>
</html>
"""
