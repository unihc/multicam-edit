# multicam-edit

A Claude Code skill that syncs, colour-matches and edits real multi-camera footage into one video. No generative AI: only ffmpeg, Python and numpy.

## Install
```bash
git clone https://github.com/unihc/multicam-edit ~/.claude/skills/multicam-edit
```

Needs `ffmpeg`, `ffprobe` and `numpy`. Usage and limits are in [SKILL.md](SKILL.md).

Tested on synthetic footage only; HDR, LUT, drift correction and real camera files are not yet tested.
