#!/usr/bin/env python3
"""Multicam editor: probe, sync by audio, plan cuts, render. ffmpeg + numpy only."""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np

SR, HOP = 8000, 80  # 100 envelope frames per second
ENV = SR // HOP

def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        sys.exit("ffmpeg/ffprobe failed: " + " ".join(cmd) + "\n" + r.stderr.decode(errors="replace")[-2000:])
    return r.stdout

def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def save(d, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)

def rate(s):
    a, b = (s or "0/1").split("/")
    return float(a) / float(b) if float(b) else 0.0

def probe(a):
    clips = {}
    for i, path in enumerate(a.files):
        d = json.loads(run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path]))
        v = next((s for s in d["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None)
        au = [s for s in d["streams"] if s["codec_type"] == "audio"]
        tags = d["format"].get("tags", {})
        model = " ".join(tags[k] for k in tags if k.lower().split(".")[-1] in ("make", "model"))
        c = {"file": os.path.abspath(path), "camera": f"cam{i+1}" if v else f"audio{i+1}",
             "role": "close" if v else "audio", "speaker": "", "duration": float(d["format"]["duration"]),
             "has_audio": bool(au), "model": model}
        if v:
            rot = next((s.get("rotation") for s in v.get("side_data_list", []) if "rotation" in s), 0)
            w, h = v["width"], v["height"]
            if abs(int(rot)) % 180 == 90: w, h = h, w
            c.update(width=w, height=h, fps=round(rate(v.get("avg_frame_rate")), 3), codec=v["codec_name"],
                     vfr=abs(rate(v.get("avg_frame_rate")) - rate(v.get("r_frame_rate"))) > 0.05,
                     transfer=v.get("color_transfer", ""), pix_fmt=v.get("pix_fmt", ""))
        clips[f"c{i+1}"] = c
    vids = [k for k, c in clips.items() if c["role"] != "audio"]
    ref = max((k for k, c in clips.items() if c["has_audio"]), key=lambda k: clips[k]["duration"], default=None)
    if not vids or not ref:
        sys.exit("Need at least one video and one file with audio.")
    fps = clips[vids[0]]["fps"]
    save({"reference": ref, "master_audio": [ref], "output": {"width": 1920, "height": 1080, "fps": round(fps)},
          "clips": clips}, a.o)
    for k, c in clips.items():
        flags = []
        if c.get("vfr"): flags.append("VFR")
        if c.get("transfer") in ("arib-std-b67", "smpte2084"): flags.append("HDR")
        if "10" in c.get("pix_fmt", ""): flags.append("10-bit (check for log)")
        if not c["has_audio"]: flags.append("NO AUDIO: cannot auto-sync, set offset")
        size = f"{c.get('width','-')}x{c.get('height','-')}@{c.get('fps','-')}"
        print(k, os.path.basename(c["file"]), size, f"{c['duration']:.1f}s", c["model"], " ".join(flags))

def pcm(path):
    # aresample first_pts=0 keeps audio on the container timeline
    b = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-af", "aresample=async=1:first_pts=0",
             "-ar", str(SR), "-f", "s16le", "-"])
    return np.frombuffer(b, np.int16).astype(np.float32)

def envelope(x):
    n = len(x) // HOP
    e = np.log1p(np.sqrt((x[:n*HOP].reshape(n, HOP) ** 2).mean(1)))
    k = min(len(e), 5 * ENV)
    return e - np.convolve(e, np.ones(k) / k, mode="same")

def xcorr(ref, clip):
    """Lag (frames) of clip start on ref timeline, and normalised score."""
    n = 1 << int(np.ceil(np.log2(len(ref) + len(clip))))
    c = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(clip, n)), n)
    lags = np.arange(-len(clip) + 1, len(ref))
    c = c[lags % n]
    # normalise by the energy actually overlapping at each lag
    cr, cc = np.concatenate([[0], np.cumsum(ref**2)]), np.concatenate([[0], np.cumsum(clip**2)])
    lo, hi = np.maximum(lags, 0), np.minimum(lags + len(clip), len(ref))
    score = c / (np.sqrt((cr[hi] - cr[lo]) * (cc[hi - lags] - cc[lo - lags])) + 1e-9)
    score[hi - lo < min(5 * ENV, len(clip), len(ref))] = 0
    i = int(np.argmax(score))
    frac = 0.0
    if 0 < i < len(score) - 1:
        y0, y1, y2 = score[i-1:i+2]
        den = y0 - 2*y1 + y2
        if den: frac = 0.5 * (y0 - y2) / den
    return lags[i] + frac, float(score[i])

def sync(a):
    p = load(a.project)
    ref = envelope(pcm(p["clips"][p["reference"]]["file"]))
    for k, c in p["clips"].items():
        if k == p["reference"]:
            c.update(offset=0.0, rate=1.0, confidence="reference"); continue
        if c.get("confidence") == "manual" or not c["has_audio"]:
            if "offset" not in c: c["confidence"] = "LOW"
            else: c["confidence"] = "manual"
            c.setdefault("rate", 1.0); continue
        e = envelope(pcm(c["file"]))
        lag, score = xcorr(ref, e)
        off, speed = lag / ENV, 1.0
        # drift: re-match 30 s windows near both ends
        win = 30 * ENV
        if len(e) > 6 * win:
            pts = []
            for s in np.linspace(0, len(e) - win, 7).astype(int):
                r0 = max(0, int(lag) + s - 2*ENV)
                seg = ref[r0:int(lag) + s + win + 2*ENV]
                if len(seg) < win: continue
                l, sc = xcorr(seg, e[s:s+win])
                if sc > 0.4: pts.append((s / ENV, (r0 + l - s) / ENV))
            if len(pts) >= 3:
                t, o = np.array(pts).T
                slope, inter = np.polyfit(t, o, 1)
                if np.abs(o - (slope*t + inter)).max() < 0.05 and abs(slope) < 0.001:
                    off, speed = float(inter), 1.0 + float(slope)
        c.update(offset=round(float(off), 4), rate=round(float(speed), 7), score=round(score, 3),
                 confidence="ok" if score >= 0.35 else "LOW")
    save(p, a.project)
    for k, c in p["clips"].items():
        print(k, c["camera"], f"offset={c.get('offset')}", f"rate={c.get('rate')}", f"score={c.get('score','-')}", c["confidence"])

def timeline(p):
    for k, c in p["clips"].items():
        if "offset" not in c or c.get("confidence") == "LOW":
            sys.exit(f"{k} is not reliably synced. Set its 'offset' and \"confidence\": \"manual\" after checking.")
    ref = p["clips"][p["reference"]]
    return ref["duration"]

def span(c):
    return c["offset"], c["offset"] + c["duration"] * c["rate"]

def plan(a):
    p = load(a.project); end = timeline(p); C = p["clips"]
    vids = {k: c for k, c in C.items() if c["role"] != "audio"}
    n = int(end * ENV)
    def on_timeline(c):
        e = pcm(c["file"]); m = len(e) // HOP
        db = 20*np.log10(np.sqrt((e[:m*HOP].reshape(m, HOP)**2).mean(1)) + 1)
        out = np.full(n, np.nan)
        src = (np.arange(n)/ENV - c["offset"]) / c["rate"] * ENV
        ok = (src >= 0) & (src < m)
        out[ok] = db[src[ok].astype(int)]
        return out
    mics = {}
    covered = np.ones(n, bool)  # where every mic was recording
    for k, c in C.items():
        who = c.get("mic") or ""
        if who and c["has_audio"]:
            x = on_timeline(c)
            covered &= ~np.isnan(x)
            x = x - np.nanpercentile(x, 20)  # above this mic's own noise floor
            mics[who] = np.fmax(mics.get(who, np.zeros(n)), np.nan_to_num(x))
    master = np.nan_to_num(on_timeline(C[p["master_audio"][0]]))
    smooth = lambda x: np.convolve(x, np.ones(ENV//2)/(ENV//2), mode="same")
    master = smooth(master)
    quiet = master < np.percentile(master, 20)
    avail = lambda t0, t1: [k for k, c in vids.items() if span(c)[0] <= t0 + 1e-6 and span(c)[1] >= t1 - 1e-6]
    edges = sorted({0.0, end, *[t for c in vids.values() for t in span(c) if 0 < t < end]})
    speaker = None
    if len(mics) >= 2:
        names = list(mics); m = np.stack([smooth(mics[x]) for x in names])
        best = m.argmax(0); s = np.sort(m, axis=0)
        speaker = np.where((s[-1] > 8) & (s[-1] - s[-2] > 3) & covered, best, -1)
    cuts, prev, last_used = [], None, {}
    for lo, hi in zip(edges, edges[1:]):
        t = lo
        while hi - t > 0.05:
            stop = min(hi, t + a.max)
            a0, a1 = int((t + a.min)*ENV), int(min(stop, hi)*ENV)
            if a1 > a0 and t + a.min < hi:
                if speaker is not None:
                    # cut when a different speaker holds for 0.7 s
                    cur = np.bincount(speaker[int(t*ENV):a0] + 1, minlength=len(mics)+1).argmax() - 1
                    hold = int(.7*ENV)
                    for i in range(a0, a1 - hold, 10):
                        w = speaker[i:i+hold]
                        if w[0] != cur and (w == w[0]).mean() > .85:
                            stop = i/ENV; break
                else:
                    q = np.flatnonzero(quiet[a0:a1])
                    target = a0 + (a1 - a0)*0.4
                    stop = ((a0 + q[np.abs(a0 + q - target).argmin()]) if len(q) else target) / ENV
            if hi - stop < a.min: stop = hi
            av = avail(t, stop)
            if not av:
                cuts.append({"start": round(t, 3), "end": round(stop, 3), "clip": None, "why": "no camera (black)"})
                t = stop; continue
            wides = [k for k in av if vids[k]["role"] == "wide"]
            pick, why = None, ""
            if speaker is not None:
                w = speaker[int(t*ENV):max(int(stop*ENV), int(t*ENV)+1)]
                idx = np.bincount(w + 1, minlength=len(mics)+1).argmax() - 1
                if idx >= 0:
                    pick = next((k for k in av if vids[k]["speaker"] == names[idx]), None); why = f"{names[idx]} speaking"
                elif wides: pick, why = wides[0], "overlap or silence"
            if pick is None:
                if not cuts and wides: pick, why = wides[0], "opening wide"
                else:
                    pool = [k for k in av if vids[k]["camera"] != prev] or av
                    pick, why = min(pool, key=lambda k: last_used.get(vids[k]["camera"], -1)), "rotation at pause"
            prev = vids[pick]["camera"]; last_used[prev] = t
            if cuts and cuts[-1]["clip"] == pick: cuts[-1]["end"] = round(stop, 3)
            else: cuts.append({"start": round(t, 3), "end": round(stop, 3), "clip": pick, "why": why})
            t = stop
    save(cuts, a.o)
    print("mode:", "per-person mics" if speaker is not None else "rotation at pauses (speaker unknown)")
    for c in cuts:
        print(f"{c['start']:8.2f} {c['end']:8.2f}  {vids[c['clip']]['camera'] if c['clip'] else 'BLACK':8} {c['why']}")

def stats(path, t):
    b = run(["ffmpeg", "-v", "error", "-ss", f"{max(t,0):.3f}", "-i", path, "-frames:v", "1",
             "-vf", "scale=160:90", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    x = np.frombuffer(b, np.uint8).reshape(-1, 3) / 255.0
    return x.mean(0), x.std(0)

def matching(p):
    """Per clip gain/offset toward the reference camera (gentle, clamped)."""
    C = p["clips"]; ref = C[p["reference"]]
    if ref["role"] == "audio":
        ref = next((c for c in C.values() if c["role"] == "wide"), next(c for c in C.values() if c["role"] != "audio"))
    out = {}
    for k, c in C.items():
        if c["role"] == "audio" or c is ref or c.get("lut") or c.get("transfer") in ("arib-std-b67", "smpte2084"): continue
        lo = max(span(c)[0], span(ref)[0]); hi = min(span(c)[1], span(ref)[1])
        if hi - lo < 1: continue
        ts = np.linspace(lo, hi, 7)[1:-1]
        sa = [stats(c["file"], (t - c["offset"])/c["rate"]) for t in ts]
        sb = [stats(ref["file"], (t - ref["offset"])/ref["rate"]) for t in ts]
        ma, da = np.mean([s[0] for s in sa], 0), np.mean([s[1] for s in sa], 0)
        mb, db = np.mean([s[0] for s in sb], 0), np.mean([s[1] for s in sb], 0)
        gain = np.clip(db/(da + 1e-6), 0.85, 1.18)
        shift = np.clip(mb - ma*gain, -0.12, 0.12)
        out[k] = "lutrgb=" + ":".join(f"{ch}='clip(val*{g:.4f}+{s*255:.2f},0,255)'" for ch, g, s in zip("rgb", gain, shift))
    return out

def render(a):
    p = load(a.project); end = timeline(p); C = p["clips"]; o = p["output"]
    cuts = load(a.cuts)
    W, H, fps = o["width"], o["height"], o["fps"]
    if a.preview: W, H = W//2//2*2, H//2//2*2
    enc = ["-c:v", "libx264", "-preset", "veryfast" if a.preview else "slow", "-crf", "28" if a.preview else "18",
           "-pix_fmt", "yuv420p"]
    match = {} if a.no_match else matching(p)
    has_z = b" zscale " in run(["ffmpeg", "-hide_banner", "-filters"])
    total = round(end*fps)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.o))) as tmp:
        parts, done = [], 0
        for i, cut in enumerate(cuts):
            stop = total if i == len(cuts)-1 else round(cut["end"]*fps)
            frames = stop - done
            if frames <= 0: continue
            start = done/fps; done = stop
            part = os.path.join(tmp, f"{i:05d}.mp4")
            k = cut["clip"]
            if k is None:
                src = ["-f", "lavfi", "-i", f"color=black:s={W}x{H}:r={fps}"]; vf = []
            else:
                c = C[k]; lo, hi = span(c)
                if start < lo - 0.05 or start + frames/fps > hi + 0.1:
                    sys.exit(f"cut {i}: {k} has no footage for {start:.2f}-{start+frames/fps:.2f}s")
                src = ["-ss", f"{max((start - c['offset'])/c['rate'], 0):.4f}", "-i", c["file"]]
                vf = []
                if c["rate"] != 1.0: vf.append(f"setpts=PTS*{c['rate']:.7f}")
                if c.get("transfer") in ("arib-std-b67", "smpte2084"):
                    if has_z: vf.append("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
                    else: print("WARNING: no zscale; HDR clip not tone-mapped:", k)
                if c.get("lut"):
                    lut = os.path.abspath(c["lut"]).replace("\\", "/").replace(":", "\\:").replace("'", "")
                    vf.append(f"lut3d=file='{lut}'")
                x = float(c.get("crop_x", 0.5))
                vf += [f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos",
                       f"crop={W}:{H}:(iw-ow)*{x}:(ih-oh)/2", "setsar=1"]
                if k in match: vf += ["format=rgb24", match[k]]
                vf += [f"fps={fps}", "tpad=stop_mode=clone:stop_duration=1", "format=yuv420p"]
            run(["ffmpeg", "-v", "error", "-y", *src, "-an", *(["-vf", ",".join(vf)] if vf else []),
                 "-r", str(fps), "-frames:v", str(frames), *enc, part])
            parts.append(part)
            print(f"segment {i+1}/{len(cuts)}", file=sys.stderr)
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f: f.writelines(f"file '{os.path.basename(x)}'\n" for x in parts)
        inputs, chains = [], []
        for n, k in enumerate(p["master_audio"]):
            c = C[k]
            inputs += ["-i", c["file"]]
            f = ["aresample=48000:async=1:first_pts=0"]
            if c["rate"] != 1.0: f.append(f"atempo={1/c['rate']:.7f}")
            if c["offset"] > 0: f.append(f"adelay={round(c['offset']*1000)}:all=1")
            else: f.append(f"atrim=start={-c['offset']:.4f},asetpts=PTS-STARTPTS")
            chains.append(f"[{n+1}:a]{','.join(f)}[a{n}]")
        m = len(chains)
        mix = "".join(f"[a{n}]" for n in range(m)) + (f"amix=inputs={m}:duration=longest:normalize=0," if m > 1 else "")
        chains.append(f"{mix}apad,atrim=0:{total/fps:.4f},loudnorm=I=-16:TP=-1.5,aresample=48000[out]")
        run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, *inputs,
             "-filter_complex", ";".join(chains), "-map", "0:v", "-map", "[out]", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.o])
    print("wrote", a.o, f"{total/fps:.2f}s {W}x{H}@{fps}")

def sheet(a):
    cuts = load(a.cuts)
    with tempfile.TemporaryDirectory() as tmp:
        for i, c in enumerate(cuts):
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{c['start'] + min(.5, (c['end']-c['start'])/2):.3f}",
                 "-i", a.video, "-frames:v", "1", "-vf", "scale=320:-2", os.path.join(tmp, f"{i:05d}.png")])
        rows = (len(cuts) + 3) // 4
        run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(tmp, "%05d.png"), "-vf", f"tile=4x{rows}:padding=4",
             "-frames:v", "1", a.o])
    print("wrote", a.o)

ap = argparse.ArgumentParser(); sp = ap.add_subparsers(required=True)
s = sp.add_parser("probe"); s.add_argument("files", nargs="+"); s.add_argument("-o", default="project.json"); s.set_defaults(f=probe)
s = sp.add_parser("sync"); s.add_argument("project"); s.set_defaults(f=sync)
s = sp.add_parser("plan"); s.add_argument("project"); s.add_argument("-o", default="cuts.json"); s.add_argument("--min", type=float, default=2.0); s.add_argument("--max", type=float, default=12.0); s.set_defaults(f=plan)
s = sp.add_parser("render"); s.add_argument("project"); s.add_argument("cuts"); s.add_argument("-o", required=True); s.add_argument("--preview", action="store_true"); s.add_argument("--no-match", action="store_true"); s.set_defaults(f=render)
s = sp.add_parser("sheet"); s.add_argument("video"); s.add_argument("cuts"); s.add_argument("-o", default="sheet.png"); s.set_defaults(f=sheet)
a = ap.parse_args(); a.f(a)
