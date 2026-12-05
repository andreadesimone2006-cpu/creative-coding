"""Crimson Eye: occhio 3D in ASCII (nero / cremisi / bianco) che segue il mouse.

Avvio:     python crimson_eye.py
Controlli: python crimson_eye.py --selftest   (nessuna finestra)
Tasti:     muovi il mouse = sguardo | spazio = battito | clic = OVERDRIVE | Esc = esci
"""
import math
import sys
import time

import numpy as np

COLS, ROWS = 168, 74                       # 12.432 caratteri, come nel video
RAMP = np.array(list(" .`:-=+*cs#%@"))     # dal carattere più vuoto al più pieno
CRIMSON = np.array([205, 18, 38], float)
WHITE = np.array([238, 230, 224], float)
FONT_SIZE = 11
R = 1.2                                    # raggio del bulbo (unità schermo)
IRIS = 0.43                                # raggio angolare dell'iride (radianti)
PUPIL = 0.17                               # raggio angolare della pupilla a scala 1
RED_LEVELS = 16                            # sfumature tra bianco (0) e cremisi (15)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _ring_table(rng, kmin, kmax, n=2048):
    """Rumore periodico su [0, 2π): somma di sinusoidi casuali, normalizzata 0..1."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    f = sum(rng.random() / k ** 0.5 * np.sin(k * a + rng.random() * 6.283) for k in range(kmin, kmax))
    return (f - f.min()) / (f.max() - f.min())


class Eye:
    def __init__(self, cell_w, cell_h, seed=7):
        rng = np.random.default_rng(seed)
        unit = COLS * cell_w / 2 / 1.3                       # pixel per unità schermo
        cols = np.arange(COLS) - COLS / 2 + 0.5
        rows = np.arange(ROWS) - ROWS / 2 + 0.5
        self.X, self.Y = np.meshgrid((cols * cell_w / unit).astype(np.float32), (rows * cell_h / unit).astype(np.float32))
        self.Z = np.sqrt(np.clip(R * R - self.X ** 2 - self.Y ** 2, 0, None))
        self.t_ang = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
        self.fib_hi = _ring_table(rng, 40, 140)
        self.fib_mid = _ring_table(rng, 4, 30)
        self.vein = _ring_table(rng, 6, 40)
        # pelle: rumore fisso, ciglia per colonna, puntini bianchi "glitch"
        self.skin_noise = rng.random((ROWS, COLS)) * 0.5 + 0.5 * np.roll(rng.random((ROWS, COLS)), 1, axis=1)
        self.lash_len = np.where(rng.random(COLS) < 0.55, rng.uniform(0.04, 0.17, COLS), 0.0)
        self.specks = rng.random((ROWS, COLS)) > 0.965
        self.rng = np.random.default_rng(seed + 1)

    def _ring(self, table, ang):
        return np.interp(ang, self.t_ang, table, period=2 * np.pi)

    def render_frame(self, t, yaw, pitch, pupil_scale, lid_open, threat=0.0, glitch=0.0):
        """Renders the 3D spherical gothic crimson-black-white ASCII eye (168x74).
        Restituisce (indici in RAMP [ROWS, COLS], colori uint8 [ROWS, COLS, 3])."""
        X, Y, Z = self.X, self.Y, self.Z

        # 1. palpebre: apertura a mandorla che si chiude verso una linea bassa
        w = np.clip(1 - (X / 1.15) ** 2, 0, None)
        y_bot = 0.42 * w ** 1.1
        y_closed = 0.38 * w ** 1.1
        y_top = y_closed + (-0.75 * w ** 0.75 - y_closed) * (lid_open / 0.88)
        inside = (np.abs(X) < 1.15) & (Y > y_top) & (Y < y_bot)

        # 2. sfera: normale in coordinate dell'occhio (rotazione inversa di yaw/pitch)
        nx, ny, nz = X / R, Y / R, Z / R
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        lx, lz = cy * nx - sy * nz, sy * nx + cy * nz
        ly, lz = cp * ny - sp * lz, sp * ny + cp * lz
        theta = np.arccos(np.clip(lz, -1, 1))                # distanza angolare dal centro pupilla
        ang = np.arctan2(ly, lx)

        # 3. iride: fibre radiali, collaretto, cripte, anello limbare; la pupilla deforma il raggio
        rp = PUPIL * pupil_scale
        u = (theta - rp) / (IRIS - rp)
        fiber = 0.6 * self._ring(self.fib_hi, ang + 0.25 * u) + 0.4 * self._ring(self.fib_mid, ang)
        L_iris = 0.4 + 0.5 * fiber ** 1.3 + 0.3 * np.exp(-((u - 0.32) / 0.07) ** 2) * fiber
        L_iris *= np.where((fiber > 0.62) & (u > 0.4) & (u < 0.7), 0.45, 1.0)
        red_iris = np.clip(1.3 - L_iris, 0.3, 1.0)
        L_iris += 0.25 * np.exp(-(u / 0.05) ** 2)            # bordo rosso della pupilla

        # 4. sclera: bianca, venature verso l'esterno, più rossa con "threat"
        veins = sum(np.exp(-(np.sin(k * ang + 3 * self._ring(self.vein, ang * m) + 4 * theta) / 0.09) ** 2)
                    for k, m in ((9, 1), (14, 2), (23, 3))) * smoothstep(0.6, 1.4, theta)
        L_scl = 0.9 - 0.25 * veins
        red_scl = np.clip(0.1 + veins * (0.45 + 0.5 * threat) + 0.3 * smoothstep(1.0, 1.7, theta), 0, 1)

        L_eye = np.where(u < 1, L_iris, L_scl)
        red_eye = np.where(u < 1, red_iris, red_scl)
        L_eye = np.where(theta < rp, 0.03, L_eye)
        L_eye *= 1 - 0.85 * np.exp(-((u - 1.0) / 0.08) ** 2)  # anello scuro attorno all'iride

        # luce dall'alto a sinistra, ombra della palpebra, angoli più scuri, riflesso
        shade = 0.45 + 0.55 * np.clip(-0.35 * nx - 0.45 * ny + 0.82 * nz, 0, 1)
        shade *= 0.25 + 0.75 * smoothstep(0.0, 0.22, Y - y_top)
        shade *= 1 - 0.5 * smoothstep(0.75, 1.15, np.abs(X))
        spec = np.exp(-(((X + 0.17) / 0.05) ** 2 + ((Y + 0.2) / 0.07) ** 2))
        L_eye = np.maximum(L_eye * shade, spec)
        red_eye = red_eye * (1 - spec)

        # 5. pelle: piega, palpebra in rilievo, borsa, ciglia, rima rossa, puntini
        d_up, d_lo = y_top - Y, Y - y_bot
        L_skin = 0.1 + 0.22 * self.skin_noise
        L_skin += 0.2 * np.exp(-((d_up - 0.12) / 0.07) ** 2) - 0.08 * np.exp(-((d_up - 0.25) / 0.035) ** 2)
        L_skin += 0.12 * np.exp(-((d_lo - 0.16) / 0.08) ** 2)
        L_skin = np.where((d_up > 0) & ((d_up < 0.04) | (d_up < self.lash_len[None, :])), 0.02, L_skin)
        rim = (d_lo > 0) & (d_lo < 0.04) & (np.abs(X) < 1.1)
        L_skin = np.where(rim, 0.5, L_skin)
        L_skin = np.where(self.specks, 0.75, L_skin)
        L_skin *= 1 - 0.7 * smoothstep(0.9, 1.5, np.hypot(X, Y * 1.3))
        red_skin = np.where(self.specks, 0.1, np.where(rim, 1.0, 0.75))

        L = np.clip(np.where(inside, L_eye, L_skin), 0, 1)
        red = np.where(inside, red_eye, red_skin)

        # 6. "Xerox" a 3 toni: contrasto, carattere dalla luminosità, rosso quantizzato a 16 livelli
        L = np.clip((L - 0.06) * 1.25, 0, 1)
        idx = np.rint(L * (len(RAMP) - 1)).astype(np.intp)
        redq = np.rint(np.clip(red, 0, 1) * (RED_LEVELS - 1)).astype(np.intp)

        # 7. glitch: righe sfasate e caratteri sparsi cremisi o bianchi
        if glitch > 0:
            g = self.rng
            for r in np.flatnonzero(g.random(ROWS) < glitch * 0.35):
                s = int(g.integers(-12, 13))
                idx[r], redq[r] = np.roll(idx[r], s), np.roll(redq[r], s)
            m = g.random(idx.shape) < glitch * 0.04
            idx[m] = g.integers(1, len(RAMP), m.sum())
            redq[m] = np.where(g.random(m.sum()) < 0.5, RED_LEVELS - 1, 0)
        return idx, redq


def glyph_atlas(font):
    """Ogni carattere di RAMP già colorato per ogni livello di rosso: (n, larghezza, altezza, 3).
    Il colore va dal nero (carattere vuoto) al cremisi o al bianco (carattere pieno)."""
    import pygame
    cw, ch = font.size("@")[0], font.get_linesize()
    atlas = np.zeros((len(RAMP) * RED_LEVELS, cw, ch, 3), np.uint8)
    for i, c in enumerate(RAMP):
        a = pygame.surfarray.array_alpha(font.render(c, True, (255, 255, 255)))
        mask = np.zeros((cw, ch))
        w, h = min(cw, a.shape[0]), min(ch, a.shape[1])
        mask[:w, :h] = a[:w, :h] / 255
        L = i / (len(RAMP) - 1)
        for q in range(RED_LEVELS):
            col = (WHITE + (CRIMSON - WHITE) * q / (RED_LEVELS - 1)) * min(1.0, L * 1.5)
            col += (WHITE - col) * smoothstep(0.85, 1.0, L)
            atlas[i * RED_LEVELS + q] = (mask[..., None] * col).astype(np.uint8)
    return atlas, cw, ch


def compose(idx, redq, atlas):
    """Incolla i caratteri colorati in un'immagine (larghezza, altezza, 3) per pygame."""
    g = atlas[(idx * RED_LEVELS + redq).T]                  # (COLS, ROWS, cw, ch, 3)
    c, r, cw, ch, _ = g.shape
    return g.transpose(0, 2, 1, 3, 4).reshape(c * cw, r * ch, 3)


def main():
    import pygame
    pygame.init()
    font = pygame.font.SysFont("consolas,couriernew,monospace", FONT_SIZE)
    atlas, cw, ch = glyph_atlas(font)
    W, H = COLS * cw, ROWS * ch
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Eye - Crimson")
    eye = Eye(cw, ch)
    rng = np.random.default_rng()
    print(f"[ENGINE] Eye - Crimson :: 3D Spherical Ink ASCII ({COLS * ROWS:,} glyphs)")
    print("[SHADER] Gothic 3-Tone Xerox Ramp  |  60.0 FPS  |  Cursor Hook: ON")

    clock, t0 = pygame.time.Clock(), time.perf_counter()
    yaw = pitch = overdrive = 0.0
    pupil, blink_t, next_blink, glitch_until, next_print = 1.0, None, 2.0, 0.0, 0.0
    while True:
        dt = clock.tick(60) / 1000
        t = time.perf_counter() - t0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                print()
                return
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE and blink_t is None:
                blink_t = t
            if ev.type == pygame.MOUSEBUTTONDOWN:
                overdrive = 1.0

        mx, my = pygame.mouse.get_pos()
        dx, dy = np.clip((mx - W / 2) / (W / 2), -1, 1), np.clip((my - H / 2) / (H / 2), -1, 1)
        k = min(1.0, dt * 12)
        yaw += (0.55 * dx - yaw) * k
        pitch += (0.45 * dy - pitch) * k
        near = 1 - min(1.0, math.hypot(dx, dy))               # cursore vicino = pupilla stretta
        overdrive = max(0.0, overdrive - dt * 1.5)
        target = 0.55 + 0.75 * (1 - near) + 0.05 * math.sin(t * 1.7)
        target += (1.75 - target) * overdrive
        pupil += (target - pupil) * min(1.0, dt * 6)

        if blink_t is None and t >= next_blink:
            blink_t = t
        closing = 0.0
        if blink_t is not None:
            p = (t - blink_t) / 0.2
            if p >= 1:
                blink_t, next_blink = None, t + rng.uniform(2.5, 6.0)
            else:
                closing = math.sin(math.pi * p)
        lid_open = float(np.clip(0.88 * (1 - closing), 0.02, 0.88))

        if rng.random() < dt * 0.25:                          # piccoli glitch spontanei
            glitch_until = t + 0.12
        glitch = max(overdrive, 0.6 if t < glitch_until else 0.0)

        idx, redq = eye.render_frame(t, yaw, pitch, pupil, lid_open, near, glitch)
        pygame.surfarray.blit_array(screen, compose(idx, redq, atlas))
        pygame.display.flip()

        if t >= next_print:
            next_print = t + 0.25
            tag = " [OVERDRIVE]" if overdrive > 0.05 or pupil > 1.0 else ""
            sys.stdout.write(f"\r[MOUSE] x={mx:04d} y={my:04d} | yaw={yaw:+.2f} pitch={pitch:+.2f} | "
                             f"pupil={pupil:.2f} | {clock.get_fps():4.1f} FPS{tag}        ")
            sys.stdout.flush()


def selftest():
    eye = Eye(6, 13)
    idx, redq = eye.render_frame(0, 0, 0, 1.0, 0.88)
    assert idx.shape == redq.shape == (ROWS, COLS)
    assert 0 <= idx.min() and idx.max() < len(RAMP) and 0 <= redq.min() and redq.max() < RED_LEVELS
    center = np.unravel_index(np.argmin(np.hypot(eye.X, eye.Y)), eye.X.shape)
    assert idx[center] <= 1, "la pupilla al centro deve essere scura"
    # guardando a destra la pupilla si sposta dove la sfera ha x = R·sin(yaw)
    idx_r, _ = eye.render_frame(0, 0.5, 0, 1.0, 0.88)
    right = np.unravel_index(np.argmin(np.hypot(eye.X - R * math.sin(0.5), eye.Y)), eye.X.shape)
    assert idx_r[right] <= 1 and idx_r[center] > 3, "lo sguardo deve seguire lo yaw"
    # occhio chiuso: molti meno caratteri pieni nella zona dell'occhio
    box = (np.abs(eye.X) < 0.8) & (np.abs(eye.Y) < 0.3)
    idx_c, _ = eye.render_frame(0, 0, 0, 1.0, 0.02)
    assert (idx[box] >= 8).sum() > 3 * (idx_c[box] >= 8).sum(), "il battito deve chiudere l'occhio"
    idx_g, redq_g = eye.render_frame(0, 0, 0, 1.75, 0.88, 1.0, 1.0)
    assert idx_g.max() < len(RAMP) and redq_g.max() < RED_LEVELS
    img = compose(idx, redq, np.zeros((len(RAMP) * RED_LEVELS, 2, 3, 3), np.uint8))
    assert img.shape == (COLS * 2, ROWS * 3, 3)
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
