"""Helpers compartidos de los montajes de comparacion (carga, bbox, celdas etiquetadas).

Usado por compare_depth_taco / compare_depth_maps_taco / _compare_inpaint_depth (visualization)
y montage_cnet / eval_cnet (raiz). Desde la raiz: from visualization.viz_utils import ...
"""
import os

import numpy as np
import cv2
from PIL import Image


def load(p):
    return np.array(Image.open(p).convert("RGB")) if os.path.exists(p) else None


def bbox_of(mask, pad=40, thr=127):
    """bbox (y0,y1,x0,x1) del objeto con margen; None si la mascara esta vacia.

    Acepta mascara uint8 (umbral thr) o booleana.
    """
    m = mask if mask.dtype == bool else mask > thr
    ys, xs = np.where(m)
    if ys.size == 0:
        return None
    H, W = m.shape
    return (max(ys.min() - pad, 0), min(ys.max() + pad, H),
            max(xs.min() - pad, 0), min(xs.max() + pad, W))


def crop_resize(img, bb, cell_h=240):
    y0, y1, x0, x1 = bb
    c = img[y0:y1, x0:x1]
    w = max(int(c.shape[1] * cell_h / max(c.shape[0], 1)), 1)
    return cv2.resize(c, (w, cell_h))


def hbar(text, w, h=26, color=(255, 255, 255)):
    bar = np.zeros((h, w, 3), np.uint8)
    cv2.putText(bar, text, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return bar


def labeled(cell, text, color=(255, 255, 255)):
    return np.vstack([hbar(text, cell.shape[1], color=color), cell])


def vlabel(text, h, w=30):
    bar = np.zeros((h, w, 3), np.uint8)
    cv2.putText(bar, text, (3, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return bar


def placeholder(cell_h=240, w=240, text="FALTA"):
    cell = np.zeros((cell_h, w, 3), np.uint8)
    cv2.putText(cell, text, (10, cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return cell


def pad_h(cells):
    """iguala alturas de las celdas de una fila (rellena por abajo)."""
    h = max(c.shape[0] for c in cells)
    return [np.pad(c, ((0, h - c.shape[0]), (0, 0), (0, 0))) for c in cells]


def pad_w(rows):
    """iguala anchos de las filas de un montaje (rellena por la derecha)."""
    W = max(r.shape[1] for r in rows)
    return [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]
