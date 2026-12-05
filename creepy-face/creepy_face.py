"""Creepy Face: volto in ASCII (bianco osso / sangue cremisi) che copia dalla webcam i movimenti di chi lo guarda,
davanti a una nebbia di sangue che sale.

Avvio:     python creepy_face.py
Controlli: python creepy_face.py --selftest   (nessuna finestra, niente webcam)
Tasti:     C = ricalibra (guarda dritto lo schermo e premi) | Esc = esci
Senza webcam il volto segue il mouse.
"""
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IMAGE = HERE / "face.jpg"
MODEL = HERE / "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
ASPECT = 560 / 700                       # larghezza / altezza di face.jpg
FONT_SIZE = 9
CHARSET = "".join(chr(c) for c in range(32, 127))
LEVELS = 32                              # toni di grigio: un carattere per tono, scelto per quantità d'inchiostro
RED_LEVELS = 16                          # sfumature tra bianco osso (0) e cremisi (15)
CRIMSON = np.array([205, 18, 38], float)
WHITE = np.array([238, 230, 224], float)
# geometria del volto in face.jpg, in frazioni dell'immagine (x, y); indice 0 = lato sinistro dello schermo
CENTER, AXES = (0.48, 0.5), (0.36, 0.46)
EYES = ((0.29, 0.415), (0.665, 0.415))
SOCKET = (0.08, 0.045)                   # semiassi delle orbite
NOSE = (0.48, 0.58)
MOUTH = (0.5, 0.745)                     # dove si toccano le labbra
CORNERS = ((0.40, 0.745), (0.615, 0.745))
MOUTH_W = 0.09                           # semilarghezza della bocca aperta
TURN = 0.07                              # spostamento della punta del naso a testa girata del tutto
EYE_R = 0.03                             # quanto si sposta il riflesso nelle orbite
JAW, SMILE_UP, BROW_UP = 0.07, 0.035, 0.03
SHARPEN = 1.5                            # contrasto locale: rughe, labbra, bordi delle orbite
FOG, FOG_RED = 0.4, 0.8                  # luminosità massima e rosso della nebbia
# movimenti del volto, (sinistra, destra) dello schermo; 0 = faccia ferma
NEUTRAL = dict(blink=np.zeros(2), gaze=np.zeros(2), jaw=np.zeros(()), smile=np.zeros(2), brow=np.zeros(2))
CALIBRATED = ("gaze", "smile", "brow")   # a riposo non sono zero: si sottrae il valore letto alla calibrazione


def depth(u, v):
    """Rilievo finto del volto: cupola ellittica + naso - orbite. 0 = sfondo, ~1.3 = naso."""
    z = np.sqrt(np.clip(1 - ((u - CENTER[0]) / AXES[0]) ** 2 - ((v - CENTER[1]) / AXES[1]) ** 2, 0, None))
    z = z + 0.35 * np.exp(-(((u - NOSE[0]) / 0.05) ** 2 + ((v - NOSE[1] + 0.04) / 0.08) ** 2))
    for ex, ey in EYES:
        z = z - 0.25 * np.exp(-(((u - ex) / 0.06) ** 2 + ((v - ey) / 0.04) ** 2))
    return np.clip(z, 0, None)


def noise_tex(n=256, seed=3):
    """Rumore frattale che si ripete ai bordi (n x n), 0..1: rumore bianco filtrato come 1/f."""
    rng = np.random.default_rng(seed)
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) / np.maximum(k, 1 / n) ** 1.7).real
    return (f - f.min()) / (f.max() - f.min())


def sample(tex, x, y):
    """Lettura bilineare con ripetizione; x, y in pixel della texture."""
    n = tex.shape[0]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.astype(np.intp) % n, y0.astype(np.intp) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    return top * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy


def fog(tex, x, y, t):
    """Nebbia che sale: due strati di rumore a velocità diverse. x, y in altezze del volto; 0..1."""
    x, y = x * 90, y * 90
    n = 0.65 * sample(tex, x + t * 3, y + t * 14) + 0.35 * sample(tex, x * 1.8 - t * 6 + 97, y * 1.8 + t * 25 + 31)
    return np.clip((n - 0.45) * 3, 0, 1) ** 1.5


def box_blur(a, r):
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(np.pad(a, r, mode="edge"), (2 * r + 1, 2 * r + 1)).mean(axis=(-2, -1))


def load_rgb(cols, rows):
    """face.jpg ridotta a 3x3 campioni per carattere: (altezza, larghezza, 3) uint8."""
    import pygame
    surf = pygame.transform.smoothscale(pygame.image.load(str(IMAGE)), (cols * 3, rows * 3))
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def expression(landmarks, blendshapes, w, h):
    """Un volto di MediaPipe (immagine già specchiata) -> (posa grezza [yaw, pitch, roll] in radianti, movimenti).
    Left/Right di MediaPipe sono i lati della persona ripresa: il suo Left sta a destra nell'immagine."""
    P = np.array([(p.x * w, p.y * h, p.z * w) for p in landmarks])
    b = {c.category_name: c.score for c in blendshapes}
    g = lambda name: b.get(name, 0.0)
    side = lambda name: np.array([g(name + "Right"), g(name + "Left")])   # (sinistra, destra) dello schermo
    look = lambda d: g("eyeLook" + d + "Left") + g("eyeLook" + d + "Right")

    def tilt(i, j, axis):
        """Quanto la retta i-j esce dallo schermo: > 0 se il punto più a destra (o più in basso) è più lontano."""
        p, q = sorted((P[i], P[j]), key=lambda p: p[axis])
        return math.atan2(q[2] - p[2], q[axis] - p[axis])

    l, r = sorted((P[33], P[263]), key=lambda p: p[0])                   # angoli esterni degli occhi
    pose = np.array([tilt(234, 454, 0), tilt(10, 152, 1), math.atan2(r[1] - l[1], r[0] - l[0])])
    return pose, dict(
        blink=np.clip((side("eyeBlink") - 0.2) / 0.45, 0, 1),            # a occhi aperti MediaPipe dà ~0.1
        gaze=1.2 * np.array([g("eyeLookInRight") + g("eyeLookOutLeft") - g("eyeLookOutRight") - g("eyeLookInLeft"),
                             look("Down") - look("Up")]),
        jaw=np.array(g("jawOpen")),
        smile=side("mouthSmile") - side("mouthFrown"),
        brow=side("browOuterUp") + g("browInnerUp") - side("browDown"),
    )


def track(state):
    """Thread: webcam -> MediaPipe -> state["face"] = (posa, movimenti), o None se non vede nessuno.
    Se qualcosa manca (webcam, mediapipe, rete per il modello) scrive il motivo in state["error"]."""
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL.exists():                                         # ~4 MB, solo la prima volta
            part = MODEL.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, part)
            part.replace(MODEL)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("webcam non trovata")
        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
                                            running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True)
        with vision.FaceLandmarker.create_from_options(opts) as marker:
            ts, t0 = 0, time.monotonic()
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("la webcam non manda immagini")
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)    # specchio: ti muovi e lui si muove con te
                rgb = cv2.convertScaleAbs(rgb, alpha=min(6.0, max(1.0, 110 / (rgb.mean() + 1))))  # stanza buia: schiarisce
                ts = max(ts + 1, int((time.monotonic() - t0) * 1000))       # MediaPipe vuole tempi sempre crescenti
                res = marker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                h, w = rgb.shape[:2]
                state["face"] = (expression(res.face_landmarks[0], res.face_blendshapes[0], w, h)
                                 if res.face_landmarks else None)
    except Exception as e:
        state["face"], state["error"] = None, str(e) or type(e).__name__


class Face:
    def __init__(self, rgb, cols, rows, face_cols):
        """rgb da load_rgb(face_cols, rows); il volto sta al centro di una griglia larga cols."""
        rgb = rgb.astype(np.float32) / 255
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        lum = 0.3 * r + 0.59 * g + 0.11 * b
        self.lum = lum + SHARPEN * (lum - box_blur(lum, 4))
        # sangue: scuro ma quasi solo rosso; il fattore su r spegne il rumore dello sfondo nero
        sat = (r - np.maximum(g, b)) / (r + 1e-3)
        self.red = np.clip((sat - 0.2) / 0.3, 0, 1) * np.clip(r / 0.06, 0, 1)
        self.h, self.w = lum.shape
        self.left = (cols - face_cols) / 2
        self.face_cols = face_cols
        self.tex = noise_tex()
        self.U, self.V = np.meshgrid((np.arange(cols) + 0.5 - self.left) / face_cols, (np.arange(rows) + 0.5) / rows)

    def render_frame(self, t, pose, ex):
        """pose = (yaw, pitch, roll): yaw e pitch in -1..1, roll in radianti (> 0 = orario); ex = movimenti
        come NEUTRAL. Ogni passo trova, per ogni carattere, il punto di face.jpg da leggere.
        Restituisce (toni, livelli di rosso)."""
        yaw, pitch, roll = pose
        # 1. inclinazione: ruota all'indietro attorno al centro, in unità quadrate (altezze del volto)
        c, s = math.cos(roll), math.sin(roll)
        x, y = (self.U - 0.5) * ASPECT, self.V - 0.5
        U, V = 0.5 + (c * x + s * y) / ASPECT, 0.5 - s * x + c * y
        # 2. parallasse: i punti in rilievo si spostano di più, così il volto sembra girarsi.
        #    Il rilievo va letto nel punto d'origine, quindi qualche iterazione per invertire lo spostamento.
        u, v = U, V
        for _ in range(3):
            z = depth(u, v)
            u, v = U - TURN * yaw * z, V - TURN * pitch * z
        # 3. espressione, sul volto fermo: per spostare in su un punto si legge più in basso (dv > 0)
        du, dv = np.zeros_like(u), np.zeros_like(v)
        mx, my = MOUTH
        drop = JAW * float(ex["jaw"]) * np.exp(-((u - mx) / 0.22) ** 2)  # il mento scende, le guance meno
        hole = (v > my) & (((u - mx) / MOUTH_W) ** 2 + ((v - my - drop / 2) / (drop / 2 + 1e-6)) ** 2 < 1)
        dv -= np.where(v > my, np.minimum(v - my, drop), 0)
        for i, ((eu, ev), (cu, cv)) in enumerate(zip(EYES, CORNERS)):
            lid = 2 * SOCKET[1] * ex["blink"][i]                           # la pelle sopra scivola giù sull'orbita
            socket = ((u - eu) / SOCKET[0]) ** 2 + ((v - ev) / SOCKET[1]) ** 2 < 1
            dv -= np.where(socket & (v < ev - SOCKET[1] + lid), lid, 0)
            dv += BROW_UP * ex["brow"][i] * np.exp(-((u - eu) / 0.09) ** 2 - ((v - ev + 0.078) / 0.05) ** 2)
            k = SMILE_UP * ex["smile"][i] * np.exp(-((u - cu) / 0.06) ** 2 - ((v - cv) / 0.04) ** 2)
            dv += k
            du += 0.6 * k * (1 if i == 0 else -1)                          # gli angoli vanno anche verso l'esterno
        u, v = u + du, v + dv

        iy = np.clip((v * self.h).astype(np.intp), 0, self.h - 1)
        ix = np.clip((u * self.w).astype(np.intp), 0, self.w - 1)
        lum, red = self.lum[iy, ix], self.red[iy, ix]
        dark = hole | (u < 0) | (u > 1)                                # bocca aperta e fuori da face.jpg
        lum, red = np.where(dark, 0, lum), np.where(dark, 0, red)

        L = np.clip((lum - 0.05) / 0.68, 0, 1) ** 0.85
        L = np.maximum(L, 0.8 * red)                                   # il sangue scuro resta leggibile

        # nebbia solo fuori dal volto, così orbite e bocca restano nere
        f = FOG * fog(self.tex, self.U * ASPECT, self.V, t) * (1 - np.clip(z * 3, 0, 1))
        red = np.where(f > L, FOG_RED, red)
        L = np.maximum(L, f)
        idx = np.rint(L * (LEVELS - 1)).astype(np.intp)
        redq = np.rint(red * (RED_LEVELS - 1)).astype(np.intp)

        # riflesso nelle orbite: dove guardi tu; segue testa e inclinazione, sparisce a occhio chiuso
        rows, cols = idx.shape
        gx, gy = np.clip(ex["gaze"], -1, 1)
        for (eu, ev), b in zip(EYES, ex["blink"]):
            if b > 0.5:
                continue
            z = depth(eu, ev)
            x = (eu + EYE_R * gx + TURN * yaw * z - 0.5) * ASPECT
            y = ev + EYE_R * gy + TURN * pitch * z - 0.5
            r = int((0.5 + s * x + c * y) * rows)
            col = int(self.left + (0.5 + (c * x - s * y) / ASPECT) * self.face_cols)
            if 0 <= r < rows and 0 <= col < cols:
                idx[r, col], redq[r, col] = LEVELS - 1, 0
        return idx, redq


def glyph_atlas(font):
    """LEVELS caratteri dal più vuoto al più pieno, già colorati per ogni livello di rosso.
    Restituisce (atlante [LEVELS * RED_LEVELS, cw, ch, 3], cw, ch)."""
    import pygame
    cw, ch = font.size("@")[0], font.get_linesize()
    masks = []
    for c in CHARSET:
        a = pygame.surfarray.array_alpha(font.render(c, True, (255, 255, 255)))
        m = np.zeros((cw, ch))
        w, h = min(cw, a.shape[0]), min(ch, a.shape[1])
        m[:w, :h] = a[:w, :h] / 255
        masks.append(m)
    ink = np.array([m.sum() for m in masks])
    pick = [int(np.argmin(np.abs(ink - target))) for target in np.linspace(0, ink.max(), LEVELS)]
    atlas = np.zeros((LEVELS * RED_LEVELS, cw, ch, 3), np.uint8)
    for i, k in enumerate(pick):
        bright = min(1.0, 0.3 + 0.9 * i / (LEVELS - 1))             # i toni scuri anche più spenti
        for q in range(RED_LEVELS):
            col = (WHITE + (CRIMSON - WHITE) * q / (RED_LEVELS - 1)) * bright
            atlas[i * RED_LEVELS + q] = (masks[k][..., None] * col).astype(np.uint8)
    return atlas, cw, ch


def compose(idx, redq, atlas):
    """Incolla i caratteri colorati in un'immagine (larghezza, altezza, 3) per pygame."""
    g = atlas[(idx * RED_LEVELS + redq).T]                         # (cols, rows, cw, ch, 3)
    c, r, cw, ch, _ = g.shape
    return g.transpose(0, 2, 1, 3, 4).reshape(c * cw, r * ch, 3)


def main():
    import threading
    import pygame
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()                  # pixel veri: niente sfocatura dallo zoom di Windows
    state = {"face": None, "error": None}
    threading.Thread(target=track, args=(state,), daemon=True).start()
    pygame.init()
    info = pygame.display.Info()
    font = pygame.font.SysFont("consolas,couriernew,monospace", FONT_SIZE)
    atlas, cw, ch = glyph_atlas(font)
    rows = (info.current_h - 150) // ch                            # spazio per barra del titolo e delle applicazioni
    face_cols = round(rows * ch * ASPECT / cw)
    cols = min((info.current_w - 100) // cw, face_cols * 2)
    face = Face(load_rgb(face_cols, rows), cols, rows, face_cols)
    W, H = cols * cw, rows * ch
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Creepy Face - webcam (C = ricalibra)")
    clock, t0 = pygame.time.Clock(), time.perf_counter()
    raw, calib, mouse = np.zeros(3), np.zeros(3), np.zeros(2)
    ex = {n: v.copy() for n, v in NEUTRAL.items()}
    base = {n: NEUTRAL[n] for n in CALIBRATED}
    seen, warned = 0, False
    while True:
        dt = clock.tick(60) / 1000
        recalibrate = False
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_c:
                recalibrate = True

        k = min(1.0, dt * 14)                                          # veloce ma senza tremolio
        tracked = state["face"]
        if tracked is not None:
            seen += 1
            raw += (tracked[0] - raw) * k
        else:
            raw += (calib - raw) * k                                   # nessuno davanti: torna dritto e fermo
        target = tracked[1] if tracked is not None else NEUTRAL
        ex = {n: ex[n] + (target[n] - ex[n]) * k for n in ex}
        if seen == 20 or recalibrate:                                  # dopo ~1/3 s che ti vede, la tua posa è "dritto"
            calib, base = raw.copy(), {n: ex[n].copy() for n in CALIBRATED}
        shown = {**ex, **{n: ex[n] - base[n] for n in CALIBRATED}}

        if state["error"]:                                             # niente webcam: comanda il mouse
            if not warned:
                print("Webcam non disponibile:", state["error"], "- il volto segue il mouse.")
                pygame.display.set_caption("Creepy Face - mouse")
                warned = True
            mx, my = pygame.mouse.get_pos()
            mouse += (np.clip([(mx - W / 2) / (W / 2), (my - H / 2) / (H / 2)], -1, 1) - mouse) * min(1.0, dt * 5)
            pose, shown = (mouse[0], mouse[1], 0.0), {**NEUTRAL, "gaze": mouse}
        else:
            d = raw - calib
            pose = (np.clip(d[0] / 0.6, -1, 1), np.clip(d[1] / 0.5, -1, 1), float(np.clip(d[2], -0.7, 0.7)))
        idx, redq = face.render_frame(time.perf_counter() - t0, pose, shown)
        pygame.surfarray.blit_array(screen, compose(idx, redq, atlas))
        pygame.display.flip()


def selftest():
    from types import SimpleNamespace as NS
    rows, face_cols, cols = 90, 160, 320
    face = Face(load_rgb(face_cols, rows), cols, rows, face_cols)
    still = (0.0, 0.0, 0.0)
    frame = lambda pose=still, t=0, **kw: face.render_frame(t, pose, {**NEUTRAL, **kw})[0]
    idx, redq = face.render_frame(0, still, NEUTRAL)
    assert idx.shape == redq.shape == (rows, cols)
    assert 0 <= idx.min() and idx.max() < LEVELS and 0 <= redq.min() and redq.max() < RED_LEVELS
    bg = (slice(None), slice(0, 60))                                   # striscia a sinistra, fuori dal volto
    assert idx[rows // 2, cols // 2] > idx[bg].max(), "il volto deve essere più chiaro della nebbia"
    assert (idx[bg] != frame(t=2)[bg]).any(), "la nebbia deve muoversi"
    assert (redq[:, 80:240] > RED_LEVELS // 2).sum() > 40, "le lacrime di sangue devono essere rosse"
    inside = depth(face.U, face.V) > 0.34
    assert (idx[inside] == frame(t=2)[inside]).all(), "la nebbia non deve entrare nel volto"

    # posa: testa girata a destra / a sinistra, in basso, inclinata in senso orario
    mid = slice(80, 240)
    cx = lambda i, r=slice(None): (i[r, mid] * np.arange(160)).sum() / i[r, mid].sum()
    cy = lambda i: (i[:, mid] * np.arange(rows)[:, None]).sum() / i[:, mid].sum()
    assert cx(frame((1, 0, 0))) > cx(idx) + 1 > cx(frame((-1, 0, 0))) + 2, "il volto deve girarsi"
    assert cy(frame((0, 1, 0))) > cy(idx) + 0.5, "il volto deve abbassarsi"
    top = slice(0, rows // 3)
    assert cx(frame((0, 0, 0.3)), top) > cx(idx, top) + 2, "con rotazione oraria la fronte va a destra"

    def box(u, v, du, dv):
        return (slice(int((v - dv) * rows), int((v + dv) * rows) + 1),
                slice(int(face.left + (u - du) * face_cols), int(face.left + (u + du) * face_cols) + 1))
    left_eye, right_eye = (box(*e, 0.05, 0.025) for e in EYES)
    closed = frame(blink=np.array([1.0, 0.0]))
    assert closed[left_eye].mean() > idx[left_eye].mean() + 3, "a occhio chiuso l'orbita si copre di pelle"
    assert (closed[right_eye] == idx[right_eye]).all(), "l'altro occhio resta aperto"
    mouth = box(MOUTH[0], MOUTH[1] + JAW / 2, 0.08, 0.02)
    assert (frame(jaw=np.array(1.0))[mouth] <= 1).sum() > (idx[mouth] <= 1).sum() + 10, "la bocca deve aprirsi"
    for kw in (dict(smile=np.ones(2)), dict(brow=np.ones(2)), dict(gaze=np.ones(2))):
        assert (frame(**kw) != idx).any(), f"{kw} deve cambiare il volto"

    # dai punti di MediaPipe alla posa: guancia destra più lontana = girato a destra, occhio destro più basso = orario
    pts = [NS(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    pts[234], pts[454] = NS(x=0.3, y=0.5, z=-0.05), NS(x=0.7, y=0.5, z=0.05)
    pts[33], pts[263] = NS(x=0.4, y=0.4, z=0.0), NS(x=0.6, y=0.45, z=0.0)
    pts[10], pts[152] = NS(x=0.5, y=0.2, z=0.0), NS(x=0.5, y=0.8, z=0.0)
    pose, ex = expression(pts, [NS(category_name="eyeBlinkLeft", score=0.9)], 100, 100)
    assert pose[0] > 0.2 and pose[2] > 0.2 and abs(pose[1]) < 1e-9
    assert ex["blink"][1] == 1 and ex["blink"][0] == 0, "il Left di MediaPipe è l'occhio a destra sullo schermo"
    assert set(ex) == set(NEUTRAL)

    img = compose(idx, redq, np.zeros((LEVELS * RED_LEVELS, 2, 3, 3), np.uint8))
    assert img.shape == (cols * 2, rows * 3, 3)
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
