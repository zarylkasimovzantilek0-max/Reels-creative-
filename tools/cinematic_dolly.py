#!/usr/bin/env python3
"""Turn a locked-off phone clip into a slow cinematic dolly shot.

    python3 tools/cinematic_dolly.py SRC.MOV projects/clinic-cinematic/shot.json out.mp4
    python3 tools/cinematic_dolly.py SRC.MOV shot.json --preview 0.5,4,7.5 --preview-dir build/preview

Pipeline (all driven by shot.json):
  1. decode at 16-bit RGB, blend 2 source frames per output frame (60p -> 24p with
     a natural ~1/30 s motion blur)
  2. per-frame monocular depth (Depth Anything V2 small, ONNX) normalised against
     a far box (back wall) and a near box (dental unit), temporal median of 3
  3. shallow depth of field: depth edges snapped to the image with a guided filter,
     background-only disk blur in linear light (no halo of the subject bleeding
     into the bokeh), 3 blur levels blended by circle-of-confusion
  4. grade: white balance, exposure with a soft highlight shoulder, lifted blacks,
     soft blue shadows / clean cool highlights, skin protected, airy background
  5. dolly: eased push-in where near pixels scale more than far ones (parallax),
     solved per output pixel, resampled straight to 2160x3840
  6. finish at 4K: luma sharpening on the in-focus area, bloom, vignette, grain
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "depth-anything-v2-small", "onnx", "model.onnx")


# ----------------------------------------------------------------------------- io
def probe(src):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:stream_side_data=rotation:format=duration",
         "-of", "json", src], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    st = info["streams"][0]
    w, h = st["width"], st["height"]
    rot = 0
    for sd in st.get("side_data_list", []):
        rot = int(sd.get("rotation", rot))
    if abs(rot) % 180 == 90:
        w, h = h, w
    return w, h, float(info["format"]["duration"])


def decode(src, w, h, fps, blend, start=None, frames=None):
    """Yield float32 RGB frames in [0,1] (sRGB encoded) at the output rate."""
    vf = (f"scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,"
          f"format=gbrp16le,tmix=frames={blend},fps={fps}")
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src, "-vf", vf, "-an"]
    if frames is not None:
        cmd += ["-frames:v", str(frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 6 * 2)
    n = w * h * 3 * 2
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint16).reshape(h, w, 3).astype(np.float32) / 65535.0
    finally:
        p.stdout.close()
        p.wait()


def encoder(out, w, h, fps, cfg):
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
           "-c:v", "libx264", "-preset", cfg["preset"], "-crf", str(cfg["crf"]),
           "-maxrate", cfg["maxrate"], "-bufsize", str(int(cfg["maxrate"].rstrip("M")) * 2) + "M",
           "-profile:v", "high", "-level", "5.1", "-x264-params", "aq-mode=3:deblock=-1,-1",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-movflags", "+faststart", out]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ------------------------------------------------------------------------- helpers
_U = np.linspace(0.0, 1.0, 65536, dtype=np.float64)
_TO_LIN = np.where(_U <= 0.04045, _U / 12.92, ((_U + 0.055) / 1.055) ** 2.4).astype(np.float32)
_TO_SRGB = np.where(_U <= 0.0031308, _U * 12.92, 1.055 * _U ** (1 / 2.4) - 0.055).astype(np.float32)


def lut(x, table):
    return table[(np.clip(x, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def box_px(box, w, h):
    x0, y0, x1, y1 = box
    return int(y0 * h), int(y1 * h), int(x0 * w), int(x1 * w)


def disk(r):
    n = int(math.ceil(r))
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    k = np.clip(r + 0.5 - np.sqrt(x * x + y * y), 0.0, 1.0)
    return k / k.sum()


def guided_filter(guide, src, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    m = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mi, mp = m(guide), m(src)
    var = m(guide * guide) - mi * mi
    cov = m(guide * src) - mi * mp
    a = cov / (var + eps)
    b = mp - a * mi
    return m(a) * guide + m(b)


# --------------------------------------------------------------------------- depth
class Depth:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model, dcfg):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.mw, self.mh = dcfg["model_input"]
        self.far = box_px(dcfg["far_ref_box"], self.mw, self.mh)
        self.near = box_px(dcfg["near_ref_box"], self.mw, self.mh)

    def __call__(self, rgb):
        x = cv2.resize(rgb, (self.mw, self.mh), interpolation=cv2.INTER_AREA)
        x = ((x - self.MEAN) / self.STD).transpose(2, 0, 1)[None].astype(np.float32)
        d = self.sess.run(None, {self.inp: x})[0][0]
        d = cv2.resize(d, (self.mw, self.mh), interpolation=cv2.INTER_LINEAR)
        f = np.median(d[self.far[0]:self.far[1], self.far[2]:self.far[3]])
        n = np.median(d[self.near[0]:self.near[1], self.near[2]:self.near[3]])
        return ((d - f) / max(n - f, 1e-6)).astype(np.float32)  # 0 = back wall, 1 = dental unit


# ------------------------------------------------------------------ depth of field
def depth_of_field(img, near, dcfg):
    """img: HxWx3 sRGB float; near: normalised nearness at model res.
    Returns (image with background blur, focus alpha 1=sharp, blur amount 0..1)."""
    h, w = img.shape[:2]
    hw, hh = w // 2, h // 2
    half = cv2.resize(img, (hw, hh), interpolation=cv2.INTER_AREA)
    g = luma(half)
    nr = cv2.resize(near, (hw, hh), interpolation=cv2.INTER_CUBIC)
    nr = guided_filter(g, nr, dcfg["guided_radius"], dcfg["guided_eps"])

    blur = 1.0 - smoothstep(dcfg["blur_full_at"], dcfg["sharp_from"], nr)   # 0 sharp .. 1 max
    weight = np.clip(blur * 2.0, 0.0, 1.0)[..., None]                       # background-only taps

    lin = lut(half, _TO_LIN)
    num_src = lin * weight
    rmax = dcfg["max_blur_px"] / 2.0
    levels = [lin]
    for r in (rmax / 3.0, rmax * 2.0 / 3.0, rmax):
        k = disk(r)
        num = cv2.filter2D(num_src, -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(weight[..., 0], -1, k, borderType=cv2.BORDER_REFLECT)[..., None]
        levels.append(np.where(den > 1e-3, num / np.maximum(den, 1e-3), lin))

    # blurred plate: level 1 below pos 1, then lerp 1->2->3; the sharp level 0 is the
    # full-res source and is mixed in at full resolution below
    pos = (blur * 3.0)[..., None]
    t12 = np.clip(pos - 1.0, 0.0, 1.0)
    t23 = np.clip(pos - 2.0, 0.0, 1.0)
    plate = np.where(pos < 2.0, levels[1] * (1 - t12) + levels[2] * t12,
                     levels[2] * (1 - t23) + levels[3] * t23)
    plate = cv2.resize(lut(plate, _TO_SRGB), (w, h), interpolation=cv2.INTER_LINEAR)

    blur_full = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = 1.0 - np.clip(blur_full * 3.0, 0.0, 1.0)                        # 1 = sharp source
    res = img * alpha[..., None] + plate * (1.0 - alpha[..., None])
    return res, alpha, blur_full


# --------------------------------------------------------------------------- grade
def skin_mask(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b) + 1e-4
    warm = (r > g) & (g > b)
    hue_ok = smoothstep(0.08, 0.18, (r - g) / mx) * (1 - smoothstep(0.42, 0.55, (r - g) / mx))
    sat_ok = smoothstep(0.15, 0.25, (r - b) / mx) * (1 - smoothstep(0.65, 0.8, (r - b) / mx))
    return np.where(warm, hue_ok * sat_ok, 0.0).astype(np.float32)


def denoise(img, skin, gc):
    """Edge-preserving cleanup of phone H.264 blockiness before the 4K upscale;
    a little stronger on skin for a clean commercial finish."""
    sm = cv2.bilateralFilter(img, 7, gc["denoise_sigma_color"], 3)
    k = (gc["denoise"] + gc["skin_smooth"] * skin)[..., None]
    return img + (sm - img) * k


def grade(img, blur, skin, gc):
    skin = skin * (1.0 - blur)
    lin = lut(img, _TO_LIN) * np.array(gc["wb_gains"], np.float32)
    lin *= 2.0 ** gc["exposure_stops"]
    k = gc["shoulder_knee"]
    lin = np.where(lin < k, lin, k + (1 - k) * np.tanh((lin - k) / (1 - k)))
    x = lut(lin, _TO_SRGB)

    s = x * x * (3 - 2 * x)
    x = x + (s - x) * gc["contrast"]
    x = gc["black_lift"] + (gc["white_point"] - gc["black_lift"]) * x

    y = luma(x)[..., None]
    chroma = x - y
    warm = np.clip((x[..., 0] - x[..., 2]) * 4.0, 0.0, 1.0)
    sat = gc["saturation"] * (1.0 - gc["background_warm_desat"] * blur * warm)
    sat = sat + (0.97 - sat) * skin
    x = y + chroma * sat[..., None]

    protect = (1.0 - gc["skin_protect"] * skin)[..., None]
    sh = (1.0 - y) ** 2
    hi = y ** 2
    x = x + (np.array(gc["shadow_tint"], np.float32) * sh + np.array(gc["highlight_tint"], np.float32) * hi) * protect

    b = blur[..., None]
    x = x + (1.0 - x) * gc["background_haze"] * b
    x = x + np.array(gc["background_cool"], np.float32) * b

    # bloom from bright areas (daylight glow on walls and ceiling strip)
    h, w = x.shape[:2]
    q = cv2.resize(x, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    hl = q * smoothstep(gc["bloom_threshold"], 1.0, luma(q))[..., None]
    hl = cv2.GaussianBlur(hl, (0, 0), gc["bloom_sigma_px"] / 4.0)
    hl = cv2.resize(hl, (w, h), interpolation=cv2.INTER_LINEAR) * gc["bloom_strength"]
    x = 1.0 - (1.0 - np.clip(x, 0, 1)) * (1.0 - hl)
    return np.clip(x, 0.0, 1.0)


# --------------------------------------------------------------------------- dolly
class Dolly:
    def __init__(self, dc, src_w, src_h, out_w, out_h):
        self.dc = dc
        self.sw, self.sh = src_w, src_h
        self.ow, self.oh = out_w, out_h
        self.lw, self.lh = out_w // 4, out_h // 4                     # map solved at low res
        u = (np.arange(self.lw, dtype=np.float32) + 0.5) / self.lw
        v = (np.arange(self.lh, dtype=np.float32) + 0.5) / self.lh
        self.u, self.v = np.meshgrid(u, v)

    @staticmethod
    def ease(t):
        return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0.0), 1.0))

    def maps(self, near, t):
        dc = self.dc
        e = self.ease(t)
        s_bg = 1.0 + (dc["scale_background_end"] - 1.0) * e
        s_fg = 1.0 + (dc["scale_foreground_end"] - 1.0) * e
        mh, mw = near.shape
        scale = mw / self.sw
        dw = smoothstep(dc["parallax_near_lo"], dc["parallax_near_hi"], near)
        dk = max(1, int(round(dc["parallax_dilate_px"] * scale)))
        dw = cv2.dilate(dw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dk + 1, 2 * dk + 1)))
        dw = cv2.GaussianBlur(dw, (0, 0), dc["parallax_smooth_px"] * scale)
        ax, ay = dc["anchor"]
        sx = ax + (self.u - ax) / s_bg
        sy = ay + (self.v - ay) / s_bg
        for _ in range(4):  # fixed point: source pixel p lands at A + (p - A) * s(p)
            d = cv2.remap(dw, sx * mw - 0.5, sy * mh - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            s = s_bg + (s_fg - s_bg) * d
            sx = ax + (self.u - ax) / s
            sy = ay + (self.v - ay) / s
        mx = cv2.resize(sx * self.sw - 0.5, (self.ow, self.oh), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(sy * self.sh - 0.5, (self.ow, self.oh), interpolation=cv2.INTER_LINEAR)
        return mx, my, s_bg, s_fg


# -------------------------------------------------------------------------- finish
class Finish:
    def __init__(self, gc, w, h, seed=7):
        self.gc = gc
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((x / w - 0.5) / 0.5) ** 2 + ((y / h - 0.5) / 0.5) ** 2 * 0.8)
        self.vig = (1.0 - gc["vignette"] * smoothstep(0.55, 1.35, r)).astype(np.float32)[..., None]
        self.rng = np.random.default_rng(seed)
        self.w, self.h = w, h

    def __call__(self, x, focus):
        gc = self.gc
        y = luma(x)
        detail = y - cv2.GaussianBlur(y, (0, 0), gc["sharpen_sigma_px"])
        detail *= smoothstep(0.004, 0.016, np.abs(detail))  # leave compression noise alone
        x = x + (detail * gc["sharpen_amount"] * focus)[..., None]
        x = x * self.vig
        n = self.rng.standard_normal((self.h // 2, self.w // 2), dtype=np.float32)
        n = cv2.resize(n, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        y = np.clip(luma(x), 0, 1)
        x = x + (n * gc["grain"] * (0.35 + 2.6 * y * (1 - y)))[..., None]
        return np.clip(x, 0.0, 1.0)


# ---------------------------------------------------------------------------- main
def render_frame(img, near, t, shot, dolly, finish):
    dcfg, gc = shot["depth_of_field"], shot["grade"]
    skin = skin_mask(img)
    img = denoise(img, skin, gc)
    dof, alpha, blur = depth_of_field(img, near, dcfg)
    graded = grade(dof, blur, skin, gc)
    mx, my, s_bg, s_fg = dolly.maps(near, t)
    big = cv2.remap(graded, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    focus = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return finish(big, focus), dict(alpha=alpha, blur=blur, s_bg=s_bg, s_fg=s_fg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("shot")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--preview", help="comma separated seconds; writes PNG stills instead of a video")
    ap.add_argument("--preview-dir", default=os.path.join(ROOT, "build", "preview"))
    a = ap.parse_args()

    shot = json.load(open(a.shot))
    oc, dcfg = shot["output"], shot["depth_of_field"]
    sw, sh, dur = probe(a.src)
    fps = oc["fps"]
    depth = Depth(a.model, dcfg)
    dolly = Dolly(shot["dolly"], sw, sh, oc["width"], oc["height"])
    finish = Finish(shot["grade"], oc["width"], oc["height"])

    if a.preview:
        os.makedirs(a.preview_dir, exist_ok=True)
        for ts in [float(s) for s in a.preview.split(",")]:
            img = next(decode(a.src, sw, sh, fps, oc["motion_blur_frames"], start=ts, frames=1))
            near = depth(img)
            out, dbg = render_frame(img, near, ts / dur, shot, dolly, finish)
            tag = f"{ts:05.2f}"
            to8 = lambda x: (np.clip(x, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(f"{a.preview_dir}/{tag}_out4k.png", to8(out))
            small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
            mask = cv2.cvtColor((dbg["alpha"] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.imwrite(f"{a.preview_dir}/{tag}_compare.jpg", np.hstack([to8(img), to8(small), mask]),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            fr = near[depth.far[0]:depth.far[1], depth.far[2]:depth.far[3]]
            print(f"t={ts:.2f}s scale bg {dbg['s_bg']:.3f} fg {dbg['s_fg']:.3f} | near p5/50/95 "
                  f"{np.percentile(near, 5):.2f}/{np.median(near):.2f}/{np.percentile(near, 95):.2f} "
                  f"wall p95 {np.percentile(fr, 95):.2f}", flush=True)
        return

    if not a.out:
        ap.error("out is required unless --preview is given")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)

    t0 = time.time()
    nears = []
    for i, img in enumerate(decode(a.src, sw, sh, fps, oc["motion_blur_frames"])):
        nears.append(depth(img))
        if i % 24 == 0:
            print(f"[depth] frame {i}  {time.time() - t0:.0f}s", flush=True)
    nf = len(nears)
    stack = np.stack(nears)
    smooth = np.empty_like(stack)
    for i in range(nf):
        # centred temporal median of 3 steadies the background; max() with the current
        # frame keeps fast-moving foreground (a swinging hand) that the median would drop
        lo, hi = max(0, i - 1), min(nf, i + 2)
        smooth[i] = np.maximum(np.median(stack[lo:hi], axis=0), stack[i]) if hi - lo == 3 else stack[i]
    del stack, nears
    print(f"[depth] {nf} frames done in {time.time() - t0:.0f}s", flush=True)

    enc = encoder(a.out, oc["width"], oc["height"], fps, oc)
    t1 = time.time()
    for i, img in enumerate(decode(a.src, sw, sh, fps, oc["motion_blur_frames"])):
        if i >= nf:
            break
        out, _ = render_frame(img, smooth[i], i / max(nf - 1, 1), shot, dolly, finish)
        enc.stdin.write((out * 65535.0 + 0.5).astype("<u2").tobytes())
        if i % 12 == 0:
            el = time.time() - t1
            print(f"[render] {i + 1}/{nf}  {el:.0f}s  eta {el / (i + 1) * (nf - i - 1):.0f}s", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("encoder failed")
    print(f"done -> {a.out}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
