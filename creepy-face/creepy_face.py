"""Creepy Face: volto in ASCII (bianco osso / sangue cremisi) che gira la testa verso il mouse.

Avvio:     python creepy_face.py
Controlli: python creepy_face.py --selftest   (nessuna finestra)
Tasti:     muovi il mouse = il volto ti segue | Esc = esci
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "crimson-eye"))
from crimson_eye import RAMP, RED_LEVELS, compose, glyph_atlas  # stessi glifi bianco/cremisi

IMAGE = HERE / "face.jpg"
ASPECT = 560 / 700                       # larghezza / altezza di face.jpg
ROWS = 70
FONT_SIZE = 11
# geometria del volto in face.jpg, in frazioni dell'immagine (x, y)
CENTER, AXES = (0.5, 0.5), (0.36, 0.46)
EYES = ((0.321, 0.421), (0.652, 0.414))
NOSE = (0.491, 0.586)
TURN = 0.06                              # spostamento della punta del naso a mouse sul bordo
EYE_R = 0.03                             # quanto si sposta il riflesso nelle pupille


def depth(u, v):
    """Rilievo finto del volto: cupola ellittica + naso - orbite. 0 = sfondo, ~1.3 = naso."""
    z = np.sqrt(np.clip(1 - ((u - CENTER[0]) / AXES[0]) ** 2 - ((v - CENTER[1]) / AXES[1]) ** 2, 0, None))
    z = z + 0.35 * np.exp(-(((u - NOSE[0]) / 0.05) ** 2 + ((v - NOSE[1] + 0.04) / 0.08) ** 2))
    for ex, ey in EYES:
        z = z - 0.25 * np.exp(-(((u - ex) / 0.06) ** 2 + ((v - ey) / 0.04) ** 2))
    return np.clip(z, 0, None)


def load_rgb(cols, rows):
    """face.jpg ridotta a 3x3 campioni per carattere: (altezza, larghezza, 3) uint8."""
    import pygame
    surf = pygame.transform.smoothscale(pygame.image.load(str(IMAGE)), (cols * 3, rows * 3))
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


class Face:
    def __init__(self, rgb, cols, rows):
        rgb = rgb.astype(np.float32) / 255
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        self.lum = 0.3 * r + 0.59 * g + 0.11 * b
        # sangue: scuro ma quasi solo rosso; il fattore su r spegne il rumore dello sfondo nero
        sat = (r - np.maximum(g, b)) / (r + 1e-3)
        self.red = np.clip((sat - 0.2) / 0.3, 0, 1) * np.clip(r / 0.06, 0, 1)
        self.h, self.w = self.lum.shape
        self.U, self.V = np.meshgrid((np.arange(cols) + 0.5) / cols, (np.arange(rows) + 0.5) / rows)

    def render_frame(self, yaw, pitch):
        """yaw, pitch in -1..1 (direzione del mouse). Restituisce (indici in RAMP, livelli di rosso)."""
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

        L = np.clip((lum - 0.06) / 0.55, 0, 1)
        L = np.maximum(L, 0.8 * red)                                  # il sangue scuro resta leggibile
        idx = np.rint(L * (len(RAMP) - 1)).astype(np.intp)
        redq = np.rint(red * (RED_LEVELS - 1)).astype(np.intp)

        # riflesso nelle orbite: segue il mouse più della testa
        rows, cols = idx.shape
        for ex, ey in EYES:
            z = depth(ex, ey)
            gx = ex + TURN * yaw * z + EYE_R * yaw
            gy = ey + TURN * pitch * z + EYE_R * pitch
            r, c = min(rows - 1, int(gy * rows)), min(cols - 1, int(gx * cols))
            idx[r, c], redq[r, c] = len(RAMP) - 1, 0
        return idx, redq


def main():
    import pygame
    pygame.init()
    font = pygame.font.SysFont("consolas,couriernew,monospace", FONT_SIZE)
    atlas, cw, ch = glyph_atlas(font)
    cols = round(ROWS * ch * ASPECT / cw)
    face = Face(load_rgb(cols, ROWS), cols, ROWS)
    W, H = cols * cw, ROWS * ch
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Creepy Face")
    clock = pygame.time.Clock()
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
        pygame.surfarray.blit_array(screen, compose(*face.render_frame(yaw, pitch), atlas))
        pygame.display.flip()


def selftest():
    cols = 120
    face = Face(load_rgb(cols, ROWS), cols, ROWS)
    idx, redq = face.render_frame(0, 0)
    assert idx.shape == redq.shape == (ROWS, cols)
    assert 0 <= idx.min() and idx.max() < len(RAMP) and 0 <= redq.min() and redq.max() < RED_LEVELS
    assert idx[ROWS // 2, cols // 2] > idx[2, 2] + 4, "il volto deve essere più chiaro dello sfondo"
    assert (redq > RED_LEVELS // 2).sum() > 20, "le lacrime di sangue devono essere rosse"
    # mouse a destra: la luce del volto si sposta a destra, a sinistra il contrario
    cx = lambda i: (i * np.arange(cols)).sum() / i.sum()
    assert cx(face.render_frame(1, 0)[0]) > cx(idx) + 1 > cx(face.render_frame(-1, 0)[0]) + 2, "il volto deve girarsi"
    cy = lambda i: (i * np.arange(ROWS)[:, None]).sum() / i.sum()
    assert cy(face.render_frame(0, 1)[0]) > cy(idx) + 0.5, "il volto deve abbassarsi"
    img = compose(idx, redq, np.zeros((len(RAMP) * RED_LEVELS, 2, 3, 3), np.uint8))
    assert img.shape == (cols * 2, ROWS * 3, 3)
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
