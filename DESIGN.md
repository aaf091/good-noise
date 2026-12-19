---
name: Silsila
description: for the sake of good noise. A spectrum-analyser instrument that shows where the protective thread sits in your voice.
colors:
  bg: "#090c11"
  panel: "#0f141b"
  panel-2: "#131a23"
  line: "#1f2834"
  line-2: "#2a3544"
  ink: "#e8edf2"
  dim: "#8d99a8"
  faint: "#7a8696"
  off: "#141c26"
  go: "#3df2a0"
  go-hover: "#62f7b6"
  go-ink: "#04140c"
  ai: "#ff4fa3"
  pro: "#36d6f5"
  err: "#ff8a7a"
typography:
  wordmark:
    fontFamily: "Michroma, Arial Narrow, sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1
    letterSpacing: "0.32em"
  display:
    fontFamily: "Michroma, Arial Narrow, sans-serif"
    fontSize: "clamp(26px, 3.1vw, 44px)"
    fontWeight: 400
    lineHeight: 1.18
    letterSpacing: "-0.01em"
  headline:
    fontFamily: "Michroma, Arial Narrow, sans-serif"
    fontSize: "clamp(20px, 2.2vw, 28px)"
    fontWeight: 400
    lineHeight: 1.25
  plate:
    fontFamily: "Michroma, Arial Narrow, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.2
    letterSpacing: "0.18em"
  lede:
    fontFamily: "Hanken Grotesk, ui-sans-serif, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.65
  body:
    fontFamily: "Hanken Grotesk, ui-sans-serif, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "Hanken Grotesk, ui-sans-serif, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 500
    lineHeight: 1.3
  readout:
    fontFamily: "Martian Mono, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "clamp(36px, 4.4vw, 56px)"
    fontWeight: 500
    lineHeight: 1
    letterSpacing: "-0.03em"
    fontFeature: "tnum"
  mono-value:
    fontFamily: "Martian Mono, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "15px"
    fontWeight: 500
    lineHeight: 1
    fontFeature: "tnum"
  mono-label:
    fontFamily: "Martian Mono, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "0.08em"
rounded:
  r: "10px"
  control: "8px"
  inner: "6px"
  tag: "4px"
  segment: "2px"
spacing:
  s1: "4px"
  s2: "8px"
  s3: "12px"
  s4: "16px"
  s5: "24px"
  s6: "32px"
  s7: "48px"
  s8: "64px"
  s9: "96px"
components:
  button-primary:
    backgroundColor: "{colors.go}"
    textColor: "{colors.go-ink}"
    rounded: "{rounded.control}"
    padding: "11px 18px"
    height: "44px"
  button-primary-hover:
    backgroundColor: "{colors.go-hover}"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "11px 18px"
    height: "44px"
  button-ghost-hover:
    backgroundColor: "{colors.panel-2}"
  panel:
    backgroundColor: "{colors.panel}"
    rounded: "{rounded.r}"
    padding: "{spacing.s5}"
  mode-selector:
    backgroundColor: "{colors.bg}"
    rounded: "{rounded.control}"
    padding: "3px"
  mode-selector-checked:
    backgroundColor: "{colors.panel-2}"
    textColor: "{colors.ink}"
    rounded: "{rounded.inner}"
  drop-zone:
    backgroundColor: "{colors.bg}"
    rounded: "{rounded.r}"
    padding: "{spacing.s6} {spacing.s5}"
  player:
    backgroundColor: "{colors.bg}"
    rounded: "{rounded.control}"
    padding: "{spacing.s1} {spacing.s3} {spacing.s1} {spacing.s1}"
  play-button:
    backgroundColor: "{colors.panel-2}"
    textColor: "{colors.ink}"
    rounded: "{rounded.inner}"
    size: "36px"
  pill:
    typography: "{typography.mono-label}"
    rounded: "{rounded.tag}"
    padding: "5px 8px"
  meter:
    backgroundColor: "{colors.off}"
    rounded: "{rounded.segment}"
    height: "10px"
---

# Design System: Silsila

## Overview

**Creative North Star: "The Hi-fi Analyser"**

The page is a piece of audio test equipment pointed at your voice. A blue-black instrument ground carries lifted panels like the faceplates of a rack unit, and the story is told by the instrument's own readings: segmented LED bars, a bracket over the speaker-identity bands, big monospaced readouts, segmented meters with a threshold tick. It shows where the thread sits instead of describing it. The page refuses the generic AI-audio-tool page of a headline, an upload card and a row of feature cards.

Colour belongs to the data, not the chrome. Text and panels stay neutral (ink, dim, faint on two panel tones); the three signal colours only appear in marks that carry meaning: bars, meters, waveforms, swatches, band labels, status pills and LEDs. The one exception is the single primary action, which borrows the "what you hear" green because protecting the file is the thing you hear stays intact.

Type is split by job. Michroma, a wide faceplate face, labels the instrument (wordmark, headline, section plates). Hanken Grotesk carries every sentence a creator reads. Martian Mono carries every number, band label and status line, so the evidence always looks measured.

**Key Characteristics:**
- Blue-black instrument ground with two lifted panel tones and 1px hairline borders; no shadows.
- Segmented LED bars and masked segment meters as the house data mark.
- Three signal colours with fixed meanings: green heard, magenta AI-heard and the thread, cyan the protected trace.
- Michroma plates, Hanken Grotesk prose, Martian Mono numbers.
- Quiet, short motion: one staggered rise on load, one staggered reveal when results land, then the analyser is the only thing that moves.

## Colors

A dark instrument palette: near-black blue neutrals, with three saturated signal colours reserved for data.

### Primary
- **Signal Green** (#3df2a0, `--go`): what a human hears (original voice bars, SNR readout and meter, quality meters, original waveform and swatch) and the single primary action (Choose a file, Download protected audio). Also the focus ring and the engine-ready LED. Text on it is **Green Ink** (#04140c, `--go-ink`); hover lifts to #62f7b6.

### Secondary
- **Thread Magenta** (#ff4fa3, `--ai`): what the cloning AI hears and the thread itself: identity-band peak caps and bracket, the woven fill during processing, the speaker-similarity readout and meter, the perturbation waveform and spectrogram swatch, the progress bar, the recording dot, text selection.

### Tertiary
- **Protected Cyan** (#36d6f5, `--pro`): the protected trace only: the protected waveform, the protected spectrogram swatch and A/B swatch.

### Neutral
- **Instrument Ground** (#090c11, `--bg`): page background, and the recessed wells inside panels (drop zone, mode selector track, player, waveform canvas, receipt).
- **Panel** (#0f141b, `--panel`): every lifted panel (analyser scope, input deck, processing stage, result panels, recent rows).
- **Panel Lift** (#131a23, `--panel-2`): selected segment, play button, hover fill.
- **Hairline** (#1f2834, `--line`) and **Hairline Strong** (#2a3544, `--line-2`): panel borders and dividers; ghost-button and dashed drop-zone borders.
- **Ink** (#e8edf2, `--ink`): primary text and the meter threshold tick.
- **Dim** (#8d99a8, `--dim`): secondary prose, hints, field labels.
- **Faint** (#7a8696, `--faint`): mono scale labels, scope header, idle LED. Kept at or above 4.5:1 on Panel.
- **Unlit Segment** (#141c26, `--off`): the dark cells of every LED bar, meter and track.
- **Error Coral** (#ff8a7a, `--err`): error text, the engine-down LED, the "check" pill.

### Named Rules
**The Data-Only Colour Rule.** Signal colours appear only in data marks and in the elements that key them (swatches, band labels, pills, LEDs); headings, prose and panels stay neutral. The single primary action is the only green surface that is not data.

**The Fixed Meaning Rule.** Green is always what you hear, magenta is always what the AI hears or the thread, cyan is always the protected trace. A colour never changes meaning between hero, processing and results, and every coloured mark that needs explaining is keyed by a 10px swatch (`.sw`) in the adjacent label.

## Typography

**Display Font:** Michroma (fallback Arial Narrow, sans-serif): a wide, squared faceplate face that reads as instrument labelling.
**Body Font:** Hanken Grotesk 400/500/600 (fallback ui-sans-serif, system-ui): warm, plain prose for creators.
**Label/Mono Font:** Martian Mono 400/500 (fallback ui-monospace, SF Mono, Menlo): every number, unit, band label and status line, always with tabular figures.

### Hierarchy
- **Wordmark** (Michroma 400, 17px, line-height 1, tracking 0.32em): SILSILA in the faceplate only.
- **Display** (Michroma 400, clamp(26px, 3.1vw, 44px), 1.18, tracking -0.01em, balanced wrap): the hero headline.
- **Headline** (Michroma 400, clamp(20px, 2.2vw, 28px), 1.25): the results heading.
- **Plate** (Michroma 400, 12px, 1.2, tracking 0.18em, uppercase): panel and section titles (Protect a recording, Listen · A/B, Measurements, Recent protections).
- **Lede** (Hanken Grotesk 400, 17px, 1.65, max 56ch): the hero promise, dim with ink emphasis.
- **Body** (Hanken Grotesk 400, 16px, 1.6): base text; notes and guide at 13 to 15px in Dim, measure 72 to 76ch.
- **Label** (Hanken Grotesk 500, 13 to 15px): field labels, readout keys, A/B and figure captions, buttons (600, 15px).
- **Readout** (Martian Mono 500, clamp(36px, 4.4vw, 56px), 1, tracking -0.03em, tabular): the two headline numbers.
- **Mono value** (Martian Mono 500, 14 to 15px, tabular): meter values, timers, record time.
- **Mono label** (Martian Mono 400, 12px, uppercase where it labels the instrument, tracking 0.06 to 0.1em): scope header, band scale, pills, "or" divider, engine status.

### Named Rules
**The Measured Number Rule.** Every numeral the product reports is Martian Mono with `font-variant-numeric: tabular-nums`. Prose never carries a metric in the sans face except inside the plain-language guide.

## Layout

- **Container:** max-width 1280px, side padding clamp(16px, 4vw, 48px).
- **Faceplate:** a 64px-min strip with a hairline bottom border: wordmark, tagline, then the engine LED pushed right.
- **Hero:** two-column grid, 7fr / 5fr, gap 48px (s7), padding 64px top, 48px bottom. Left: headline, lede, then the analyser scope 48px below. Right: the input deck.
- **Results:** a 12-column grid with 16px gaps. Readouts span 6 + 6; A/B spans 7, Measurements 5; guide, spectrograms and receipt span 12.
- **Spacing:** the s1 to s9 scale (4, 8, 12, 16, 24, 32, 48, 64, 96px). Panels pad 24px (s5) on desktop, 16px (s4) on phones; the processing stage pads 32px.
- **Breakpoints:** at 1024px and below the hero stacks to one column and reorders to analyser strip, headline, lede, deck, and every results panel spans 12. At 640px and below the faceplate wraps (tagline to its own line), the analyser shrinks to 64px tall with its header hidden, A/B and spectrogram pairs stack, and action rows go full width.

### Named Rules
**The Instrument Early Rule.** On narrow screens the order is headline, lede, a short labelled analyser strip, then the deck: the instrument appears before the upload, and both fit in the first phone screen.

## Elevation & Depth

Flat. Depth comes from tone, not shadow: recessed wells use the Instrument Ground colour inside a Panel, lifted elements use Panel Lift, and every container is bounded by a 1px Hairline border. The only box-shadow in the system is the 1px inset ring on the checked mode segment (`inset 0 0 0 1px #2a3544`), which reads as a border, not as elevation.

### Named Rules
**The No-Shadow Rule.** No drop shadows anywhere. If something needs to read as raised, move it one tone up (bg, panel, panel-2) and give it a hairline.

## Shapes

A small, graded radius set: 10px (`--r`) for panels and the drop zone; 8px for buttons, the mode selector track, the player, recent rows and the receipt; 6px for inner elements (checked segment, play button, waveform canvas, spectrogram images); 4px for pills, tags, the bracket top and the focus ring; 2px for LED segments, meter bars and swatches. Borders are always 1px; the drop zone is the one dashed border. Circles appear only as 8px LEDs and the recording dot.

## Components

### Segmented Analyser (signature)
The hero's live instrument. A canvas of vertical bars built from 3px lit segments with 2px gaps (scaled by device pixel ratio), bars 3px apart, one band per ~14px of width (16 minimum, 48 in the hero, 64 in the processing view). Lit segments are Signal Green, unlit are Unlit Segment. Inside the identity region (56% to 86% of the width) each bar carries a single magenta peak-cap segment, a 1px magenta bracket (55% opacity, 4px top corners) frames the region, and a mono scale beneath names low, phonetic content (dim) and identity · the thread (magenta). In the processing view the same component becomes the weave: the bars settle from chaos as progress rises and the identity bars fill with magenta from the bottom up. It is labelled an illustration, never presented as the user's audio. It animates only while on screen and the tab is visible.

### Segment Meter (signature)
A 10px track of 6px segments with 2px gaps drawn as a repeating gradient in Unlit Segment, with the fill masked to the same segments and scaled from the left. A 2px Ink tick extends 4px above and below the track to mark the pass threshold, with a mono scale (min, threshold, max) beneath. Fill colour follows meaning: green for human-perception metrics, magenta for speaker similarity. Each measurement row pairs label and meaning, a mono value and a pass/check pill.

### Readout
Panel with a swatch-keyed label (What you hear / What the cloning AI hears), a Readout-size mono number in the signal colour, a dim description and a segment meter.

### A/B Transport
Authored player replacing native audio controls: a recessed bar holding a 36px Panel Lift play button (6px radius, scale 0.94 on press), a segmented seek track (4px segments, 2px gaps, 8px tall, Ink fill masked to segments, keyboard-operable slider) and a tabular mono time. Original is keyed green, Protected cyan; the thread waveform below is keyed magenta and amplified, with its gain stated in the note.

### Buttons
- **Primary** (Signal Green fill, Green Ink text, 600 15px, 8px radius, 11px 18px, 44px min height): one per view, for the main action. Hover (pointer devices only) lifts to #62f7b6; press scales to 0.97.
- **Ghost** (transparent, Ink text, 500, Hairline Strong border): secondary actions (sample, record, receipt, protect another). Hover fills Panel Lift with a Dim border; disabled drops to 40% opacity.
- Icons are inline 16px stroked SVGs.

### Mode Selector
Three-way segmented radio on a recessed track (bg, 1px Hairline, 8px radius, 3px padding). The checked segment lifts to Panel Lift with Ink text and an inset hairline; unselected segments are Dim.

### Drop Zone
The primary input: recessed well with a dashed Hairline Strong border, a green upload icon, a sans title, a dim format line and a primary-styled "Choose a file". Drag-over and hover turn the border green and the fill #0b1512.

### Panels and Plates
Every section is a Panel (10px radius, hairline, 24px padding) titled by a Michroma Plate. Standalone section plates extend a hairline rule to the right edge.

### Status
The engine LED in the faceplate: Faint while checking, green when ready, coral when down; ink, blinking, while the engine warms. Pills (mono 12px uppercase, 4px radius, 1px border) read pass in green or check in coral.

## Do's and Don'ts

### Do:
- **Do** keep text and panels neutral and put Signal Green (#3df2a0), Thread Magenta (#ff4fa3) and Protected Cyan (#36d6f5) only into data marks and the swatches, labels, pills and LEDs that key them.
- **Do** key every coloured mark with a 10px swatch (2px radius) in its label.
- **Do** draw new data as segmented marks (3px or 6px lit segments with 2px gaps on the Unlit Segment #141c26), matching the analyser and meters.
- **Do** set every number in Martian Mono with tabular figures.
- **Do** use the s1 to s9 spacing scale and the 10/8/6/4/2px radius set.
- **Do** put hover styles inside `@media (hover:hover)` so taps never leave sticky states.
- **Do** use the 130ms ease-out (`--fast`) for control feedback and the `--ease-out` curve (cubic-bezier(.16,1,.3,1)) for anything that travels.
- **Do** give every animation a reduced-motion path that lands on the final state, and render the analyser as a still frame when motion is reduced.

### Don't:
- **Don't** colour headings, prose or panel backgrounds with a signal colour, and don't add a second filled primary button to a view.
- **Don't** reassign a signal colour's meaning (cyan for a status, magenta for an action, green for decoration).
- **Don't** add drop shadows, glows or gradients to lift surfaces; step the tone and add a hairline.
- **Don't** fall back to native audio controls or smooth, unsegmented progress fills for results data.
- **Don't** add a row of feature cards or a generic upload card above the fold; the analyser carries the explanation.
- **Don't** set prose in Michroma or numbers in Hanken Grotesk.
- **Don't** add motion that loops outside live state: only the analyser, the warming LED and the recording dot move continuously.
