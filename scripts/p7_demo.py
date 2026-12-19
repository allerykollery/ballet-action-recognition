"""Step 7 - Demo: run the final model (E1, seed 42) on unseen clips and draw the
skeleton, the predicted label, its confidence and the true label on the video.

How the prediction is shown
  * the clip is processed exactly like the dataset: MediaPipe world landmarks
    -> 30 Hz -> E1 post-processing -> 30-frame windows, stride 15
  * every video frame shows the window whose centre is closest in time
    (one new prediction every 0.5 s); the bar at the bottom shows every
    window of the clip, coloured by predicted class, and the time cursor

Usage (Windows, project folder, ai_ml_final environment):
    python scripts\\p7_demo.py --clips C:\\clips\\demi_plie\\plie_03.mp4 C:\\clips\\arabesque\\arabesque_01.mp4 --out demo.mp4
The true label is taken from the file name (plie_ / battement_ / arabesque_).
--max_seconds trims each clip. Landmarks are cached next to --out
(`<name>_landmarks.npz`) so re-rendering does not re-run MediaPipe.
"""
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import ROOT, CLASSES, TARGET_FPS, clip_class, resample, postprocess  # noqa: E402

MODEL = ROOT / "checkpoints" / "E1_smooth_floor" / "seed42" / "best_mlp.pth"
SEQ, STRIDE = 30, 15
W, H, VW, PANEL_H = 1280, 720, 860, 616          # canvas, video area width, height above timeline
NAMES = {"demi_plie": "Demi plié", "grand_battement": "Grand battement", "arabesque": "Arabesque"}
COLORS = {"demi_plie": (37, 125, 224), "grand_battement": (244, 114, 48), "arabesque": (0, 184, 148)}
OK, BAD = (0, 138, 23), (214, 40, 40)
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]


def font(size, bold=False):
    for f in (("Inter-Bold.otf" if bold else "Inter-Regular.otf"),
              "/usr/share/fonts/opentype/inter/" + ("Inter-Bold.otf" if bold else "Inter-Regular.otf"),
              ("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def extract(path, cache):
    """World landmarks (for the model) and image landmarks (for drawing)."""
    if cache.is_file():
        d = np.load(cache)
        return d["world"], d["image"], d["detected"], float(d["fps"])
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    world, image, det = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if r.pose_world_landmarks:
            world.append([[l.x, -l.y, l.z] for l in r.pose_world_landmarks.landmark])
            image.append([[l.x, l.y, l.visibility] for l in r.pose_landmarks.landmark])
            det.append(True)
        else:
            world.append(np.zeros((33, 3)).tolist())
            image.append(np.full((33, 3), np.nan).tolist())
            det.append(False)
    cap.release()
    pose.close()
    world, image, det = np.asarray(world), np.asarray(image, np.float32), np.asarray(det)
    np.savez(cache, world=world, image=image, detected=det, fps=fps)
    return world, image, det, fps


def predict(world, det, fps):
    import torch
    from p3_train_mlp_ballet import ActionMLP
    frames = np.flatnonzero(det)
    seq = postprocess(resample(frames.astype(float), world[det], fps), "smooth_floor")
    feat = seq.reshape(len(seq), 99)
    starts = list(range(0, len(feat) - SEQ + 1, STRIDE))
    X = torch.tensor(np.stack([feat[s:s + SEQ] for s in starts]), dtype=torch.float32)
    model = ActionMLP(input_size=SEQ * 99, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(X), 1).numpy()
    t0 = frames[0] / fps
    centres = t0 + (np.asarray(starts) + (SEQ - 1) / 2) / TARGET_FPS
    return prob, centres


def draw_skeleton(img, pts, x0, y0, scale):
    for a, b in BONES:
        pa, pb = pts[a], pts[b]
        if np.isnan(pa[0]) or np.isnan(pb[0]) or min(pa[2], pb[2]) < 0.3:
            continue
        p1 = (int(x0 + pa[0] * scale[0]), int(y0 + pa[1] * scale[1]))
        p2 = (int(x0 + pb[0] * scale[0]), int(y0 + pb[1] * scale[1]))
        leg = a >= 23
        cv2.line(img, p1, p2, (255, 255, 255), 5 if leg else 4, cv2.LINE_AA)
        cv2.line(img, p1, p2, (40, 200, 255) if leg else (255, 200, 60), 3 if leg else 2, cv2.LINE_AA)


def panel(true_cls, prob, k, n_win, fonts):
    """Right-hand panel + timeline, drawn with PIL (RGB)."""
    im = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(im)
    x = VW + 28
    pred = CLASSES[int(prob.argmax())]
    correct = pred == true_cls
    d.text((x, 30), "PREDICTION", font=fonts["s"], fill=(110, 110, 110))
    d.text((x, 52), NAMES[pred], font=fonts["xl"], fill=COLORS[pred])
    d.rounded_rectangle((x, 112, x + 150, 146), 8, fill=OK if correct else BAD)
    d.text((x + 14, 117), "CORRECT" if correct else "WRONG", font=fonts["mb"], fill=(255, 255, 255))
    d.text((x, 175), "CONFIDENCE", font=fonts["s"], fill=(110, 110, 110))
    for i, c in enumerate(CLASSES):
        y = 200 + i * 62
        d.text((x, y), NAMES[c], font=fonts["m"], fill=(40, 40, 40))
        d.text((x + 300, y), f"{prob[i] * 100:4.0f}%", font=fonts["m"], fill=(40, 40, 40))
        d.rounded_rectangle((x, y + 30, x + 360, y + 46), 4, fill=(228, 228, 228))
        if prob[i] > 0.01:
            d.rounded_rectangle((x, y + 30, x + max(8, int(360 * prob[i])), y + 46), 4, fill=COLORS[c])
    d.line((x, 400, x + 360, 400), fill=(220, 220, 220), width=1)
    d.text((x, 418), "TRUE LABEL", font=fonts["s"], fill=(110, 110, 110))
    d.text((x, 440), NAMES[true_cls], font=fonts["l"], fill=(40, 40, 40))
    d.text((x, 500), f"window {k + 1} / {n_win}", font=fonts["s"], fill=(110, 110, 110))
    d.text((28, PANEL_H + 8), "prediction over the whole clip", font=fonts["s"], fill=(110, 110, 110))
    return np.asarray(im)[:, :, ::-1].copy()


def render_clip(path, out, fonts, max_seconds, cache_dir):
    name = Path(path).stem
    true_cls = clip_class(name)
    world, image, det, fps = extract(path, cache_dir / f"{name}_landmarks.npz")
    prob, centres = predict(world, det, fps)
    cap = cv2.VideoCapture(str(path))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = min(n_src / fps, max_seconds or 1e9)
    bounds = np.concatenate([[0], (centres[1:] + centres[:-1]) / 2, [n_src / fps]])
    wins = [(bounds[j], min(bounds[j + 1], dur), CLASSES[int(prob[j].argmax())])
            for j in range(len(prob)) if bounds[j] < dur]
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(VW / src_w, PANEL_H / src_h)
    vw, vh = int(src_w * s), int(src_h * s)
    x0, y0 = (VW - vw) // 2, (PANEL_H - vh) // 2
    frames_out, cur, src_idx, frame = int(dur * TARGET_FPS), -1, -1, None
    shown = []
    for i in range(frames_out):
        t = i / TARGET_FPS
        want = min(int(t * fps), n_src - 1)
        while src_idx < want:
            ok, f = cap.read()
            if not ok:
                break
            frame, src_idx = f, src_idx + 1
        k = int(np.argmin(np.abs(centres - t)))
        if k != cur:
            base, cur = panel(true_cls, prob[k], k, len(prob), fonts), k
        canvas = base.copy()
        canvas[y0:y0 + vh, x0:x0 + vw] = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_AREA)
        draw_skeleton(canvas, image[src_idx], x0, y0, (vw, vh))
        # moving time cursor
        tx0, tx1, ty = 28, W - 28, PANEL_H + 38
        cv2.rectangle(canvas, (tx0, ty - 8), (tx1, ty + 34), (250, 250, 250), -1)
        for c0, c1, pc in wins:
            a, b = int(tx0 + (tx1 - tx0) * c0 / dur), int(tx0 + (tx1 - tx0) * c1 / dur)
            cv2.rectangle(canvas, (a, ty), (max(a + 1, b - 1), ty + 26), COLORS[pc][::-1], -1)
        cx = int(tx0 + (tx1 - tx0) * t / dur)
        cv2.rectangle(canvas, (cx - 2, ty - 6), (cx + 2, ty + 32), (20, 20, 20), -1)
        out.write(canvas)
        shown.append(k)
    cap.release()
    used = sorted(set(shown))
    return {"clip": name, "true": true_cls, "seconds": round(dur, 1),
            "video_pred": CLASSES[int(prob[used].mean(0).argmax())],
            "window_acc_shown": float(np.mean([CLASSES[int(prob[j].argmax())] == true_cls for j in used]))}


def title_card(out, fonts, lines, seconds):
    im = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(im)
    y = H // 2 - 40 * len(lines)
    for text, f, color in lines:
        w = d.textlength(text, font=fonts[f])
        d.text(((W - w) / 2, y), text, font=fonts[f], fill=color)
        y += {"xl": 80, "l": 60, "m": 44}[f]
    frame = np.asarray(im)[:, :, ::-1].copy()
    for _ in range(int(seconds * TARGET_FPS)):
        out.write(frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--max_seconds", type=float, nargs="*", default=None,
                    help="one value per clip (0 = full clip)")
    args = ap.parse_args()
    fonts = {"s": font(17), "m": font(22), "mb": font(22, True), "l": font(32, True), "xl": font(44, True)}
    cache_dir = Path(args.out).resolve().parent
    out = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), TARGET_FPS, (W, H))
    title_card(out, fonts, [("Ballet action recognition", "xl", (30, 30, 30)),
                            ("Demi plié   ·   Grand battement   ·   Arabesque", "m", (90, 90, 90))], 3)
    log = []
    for i, c in enumerate(args.clips):
        ms = args.max_seconds[i] if args.max_seconds else 0
        title_card(out, fonts, [(f"Test clip {i + 1} / {len(args.clips)}", "m", (90, 90, 90)),
                                (NAMES[clip_class(Path(c).stem)], "l", COLORS[clip_class(Path(c).stem)])], 1.2)
        log.append(render_clip(c, out, fonts, ms, cache_dir))
        print(log[-1], flush=True)
    out.release()


if __name__ == "__main__":
    main()
