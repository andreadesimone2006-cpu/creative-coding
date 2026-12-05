"""Creepy Face: volto in ASCII (bianco osso / sangue cremisi) che gira la testa verso il mouse,
davanti a una nebbia di sangue che sale.

Avvio:     python creepy_face.py
Controlli: python creepy_face.py --selftest   (nessuna finestra)
Tasti:     muovi il mouse = il volto ti segue | Esc = esci
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IMAGE = HERE / "face.jpg"
ASPECT = 560 / 700                       # larghezza / altezza di face.jpg
FONT_SIZE = 9
CHARSET = "".join(chr(c) for c in range(32, 127))
LEVELS = 32                              # toni di grigio: un carattere per tono, scelto per quantità d'inchiostro
RED_LEVELS = 16                          # sfumature tra bianco osso (0) e cremisi (15)
CRIMSON = np.array([205, 18, 38], float)
WHITE = np.array([238, 230, 224], float)
# geometria del volto in face.jpg, in frazioni dell'immagine (x, y)
CENTER, AXES = (0.5, 0.5), (0.36, 0.46)
EYES = ((0.321, 0.421), (0.652, 0.414))
NOSE = (0.491, 0.586)
TURN = 0.06                              # spostamento della punta del naso a mouse sul bordo
EYE_R = 0.03                             # quanto si sposta il riflesso nelle pupille
SHARPEN = 1.5                            # contrasto locale: rughe, labbra, bordi delle orbite
FOG, FOG_RED = 0.4, 0.8                  # luminosità massima e rosso della nebbia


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

    def render_frame(self, yaw, pitch, t):
        """yaw, pitch in -1..1 (direzione del mouse), t in secondi. Restituisce (toni, livelli di rosso)."""
        # parallasse: i punti in rilievo si spostano di più, così il volto sembra girarsi.
        # Il rilievo va letto nel punto d'origine, quindi qualche iterazione per invertire lo spostamento.
        U, V = self.U, self.V
        su, sv = U, V
        for _ in range(3):
            z = depth(su, sv)
            su, sv = U - TURN * yaw * z, V - TURN * pitch * z
        iy = np.clip((sv * self.h).astype(np.intp), 0, self.h - 1)
        ix = np.clip((su * self.w).astype(np.intp), 0, self.w - 1)
        lum, red = self.lum[iy, ix], self.red[iy, ix]
        outside = (su < 0) | (su > 1)                                  # oltre i bordi di face.jpg: solo nebbia
        lum, red = np.where(outside, 0, lum), np.where(outside, 0, red)

        L = np.clip((lum - 0.05) / 0.68, 0, 1) ** 0.85
        L = np.maximum(L, 0.8 * red)                                   # il sangue scuro resta leggibile

        # nebbia solo fuori dal volto, così orbite e bocca restano nere
        f = FOG * fog(self.tex, U * ASPECT, V, t) * (1 - np.clip(z * 3, 0, 1))
        red = np.where(f > L, FOG_RED, red)
        L = np.maximum(L, f)
        idx = np.rint(L * (LEVELS - 1)).astype(np.intp)
        redq = np.rint(red * (RED_LEVELS - 1)).astype(np.intp)

        # riflesso nelle orbite: segue il mouse più della testa
        rows, cols = idx.shape
        for ex, ey in EYES:
            z = depth(ex, ey)
            gx = ex + TURN * yaw * z + EYE_R * yaw
            gy = ey + TURN * pitch * z + EYE_R * pitch
            r, c = min(rows - 1, int(gy * rows)), min(cols - 1, int(self.left + gx * self.face_cols))
            idx[r, c], redq[r, c] = LEVELS - 1, 0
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
    import time
    import pygame
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()                  # pixel veri: niente sfocatura dallo zoom di Windows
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
    pygame.display.set_caption("Creepy Face")
    clock, t0 = pygame.time.Clock(), time.perf_counter()
    yaw = pitch = 0.0
    while True:
        dt = clock.tick(60) / 1000
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
        mx, my = pygame.mouse.get_pos()
        k = min(1.0, dt * 5)                                           # inseguimento lento, da fantasma
        yaw += (np.clip((mx - W / 2) / (W / 2), -1, 1) - yaw) * k
        pitch += (np.clip((my - H / 2) / (H / 2), -1, 1) - pitch) * k
        idx, redq = face.render_frame(yaw, pitch, time.perf_counter() - t0)
        pygame.surfarray.blit_array(screen, compose(idx, redq, atlas))
        pygame.display.flip()


def selftest():
    rows, face_cols, cols = 90, 160, 320
    face = Face(load_rgb(face_cols, rows), cols, rows, face_cols)
    idx, redq = face.render_frame(0, 0, 0)
    assert idx.shape == redq.shape == (rows, cols)
    assert 0 <= idx.min() and idx.max() < LEVELS and 0 <= redq.min() and redq.max() < RED_LEVELS
    bg = (slice(None), slice(0, 60))                                   # striscia a sinistra, fuori dal volto
    assert idx[rows // 2, cols // 2] > idx[bg].max(), "il volto deve essere più chiaro della nebbia"
    assert (idx[bg] != face.render_frame(0, 0, 2)[0][bg]).any(), "la nebbia deve muoversi"
    assert (redq[:, 80:240] > RED_LEVELS // 2).sum() > 40, "le lacrime di sangue devono essere rosse"
    inside = depth(face.U, face.V) > 0.34
    assert (idx[inside] == face.render_frame(0, 0, 2)[0][inside]).all(), "la nebbia non deve entrare nel volto"
    # mouse a destra: la luce del volto si sposta a destra, a sinistra il contrario
    mid = slice(80, 240)
    cx = lambda i: (i[:, mid] * np.arange(160)).sum() / i[:, mid].sum()
    assert cx(face.render_frame(1, 0, 0)[0]) > cx(idx) + 1 > cx(face.render_frame(-1, 0, 0)[0]) + 2, "il volto deve girarsi"
    cy = lambda i: (i[:, mid] * np.arange(rows)[:, None]).sum() / i[:, mid].sum()
    assert cy(face.render_frame(0, 1, 0)[0]) > cy(idx) + 0.5, "il volto deve abbassarsi"
    img = compose(idx, redq, np.zeros((LEVELS * RED_LEVELS, 2, 3, 3), np.uint8))
    assert img.shape == (cols * 2, rows * 3, 3)
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
