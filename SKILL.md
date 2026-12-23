---
name: multicam-edit
description: Use when the user gives real footage from two or more cameras or mics of the same event (any camera models, resolutions, frame rates) and wants it synced, colour-matched, arranged and edited into one finished video with angle switching. No generative AI (no Seedance, Omni, Veo); only ffmpeg and local Python. Triggers - "multicam edit", "multi camera setup", "sync my cameras", "podcast edit from these angles", "multicam edit karo". For a single take turned into virtual AI angles use the `multicam` skill instead.
---

# Multicam Edit (real footage, no generative AI)

Everything goes through `scripts/mc.py` (needs ffmpeg, ffprobe, numpy). Source files are never modified.
Run it from a new work folder, not from the folder holding the footage.

## Workflow
1. **Inventory:** `python <skill>/scripts/mc.py probe FILES... -o project.json`
   Lists camera model, size, fps, variable frame rate, HDR/log hints, audio. Show the user this table.
2. **Ask only what cannot be read from the files** (one message): who is on which camera; which camera is
   the wide shot; is there a separate recorder or per-person mic; output shape (16:9 or 9:16) ; is any camera shot in log (needs its LUT).
3. **Fill `project.json`** per clip: `camera` (same name for split files of one camera), `role`
   (`wide`, `close`, `audio`), `speaker` (for close), optional `lut` (.cube), `mic` (for an `audio`
   clip: the speaker whose mic it is). Set `reference` to the longest continuous clip with good audio,
   `master_audio` to the clip(s) used for sound, and `output` width/height/fps.
4. **Sync:** `mc.py sync project.json`. Any clip marked `LOW` confidence must be checked by the user or
   given a manual `offset` (seconds after the reference starts). Never render a LOW clip silently.
5. **Cut list:** `mc.py plan project.json -o cuts.json` (`--min 2.0 --max 12`). Show it as a table and let
   the user change any line; `cuts.json` is meant to be edited.
6. **Preview, then final:** `mc.py render project.json cuts.json -o preview.mp4 --preview`, then
   `mc.py sheet preview.mp4 cuts.json -o sheet.png` and LOOK at it (framing, black frames, colour, rotation).
   Listen-check lip sync is the user's job; say so. Then render without `--preview`.
7. Deliver the video, `cuts.json`, and a plain statement of anything unverified.

## How switching is decided (tell the user which mode applied)
- **Per-person mics** (`mic` set on two or more audio or close clips): the loudest mic picks that person's
  close-up; overlapping talk or silence goes wide.
- **Otherwise:** the tool cannot know who is talking from a mixed track. It rotates angles at pauses.
  Offer to fix speakers by hand: transcribe with Whisper (`word_timestamps=True`), look at frames, and
  edit the `clip` values in `cuts.json`.

## Rules
- Master audio runs continuously; only picture is cut.
- Colour matching is a gentle per-channel gain/offset toward the reference. It does not replace a LUT for
  log footage or a colourist. `--no-match` turns it off.
- HDR (HLG/PQ) is tone-mapped to SDR when ffmpeg has `zscale`; the script warns otherwise.
- 9:16 output centre-crops; set `crop_x` (0 to 1) per clip to keep the face in frame. It does not track faces.
- Extras only on request: captions from a Whisper transcript, music, titles.
