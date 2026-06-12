"""taco_io — utilidades compartidas del pipeline TACO (rutas, calibracion, I/O del dataset).

Centraliza el acceso al dataset para que exo/ego y sus mascaras usen el mismo mapeo y queden
alineados. Hechos: mascara[i] <-> frame i*5 (stride 5); extrinsecos world->cam (exo y ego);
las mascaras exo son mapa de etiquetas de instancia (el target suele ser label 4).
"""
import os
import json
import numpy as np
import cv2

BASE_DEFAULT = os.environ.get('TACO_DATASET', r'C:\Users\Luis\Documents\TFM\Data\TacoDataset')
MASK_STRIDE = 5


def paths(acc, seq, base=BASE_DEFAULT):
    return {
        'exo_video':  lambda cam: os.path.join(base, 'Allocentric_RGB_Videos', acc, seq, f'{cam}.mp4'),
        'ego_video':  os.path.join(base, 'Egocentric_RGB_Videos', acc, seq, 'color.mp4'),
        'exo_calib':  os.path.join(base, 'Allocentric_Camera_Parameters', acc, seq, 'calibration.json'),
        'ego_intr':   os.path.join(base, 'Egocentric_Camera_Parameters', acc, seq, 'egocentric_intrinsic.txt'),
        'ego_extr':   os.path.join(base, 'Egocentric_Camera_Parameters', acc, seq, 'egocentric_frame_extrinsic.npy'),
        'seg':        lambda cam: os.path.join(base, '2D_Segmentation', acc, seq, f'{cam}_masks.npy'),
        'obj_pose':   lambda obj: os.path.join(base, 'Object_Poses', acc, seq, f'{obj}.npy'),
    }


def load_exo_calib(acc, seq, cam, base=BASE_DEFAULT):
    """Devuelve dict con K(3x3), R(3x3), T(3), dist(5), size=(w,h). Convencion world->cam."""
    with open(paths(acc, seq, base)['exo_calib']) as f:
        cc = json.load(f)[cam]
    return {
        'K':    np.array(cc['K'], dtype=np.float64).reshape(3, 3),
        'R':    np.array(cc['R'], dtype=np.float64).reshape(3, 3),
        'T':    np.array(cc['T'], dtype=np.float64).reshape(3),
        'dist': np.array(cc['distCoeff'], dtype=np.float64),
        'size': (int(cc['imgSize'][0]), int(cc['imgSize'][1])),  # (w,h)
    }


def load_ego_calib(acc, seq, base=BASE_DEFAULT):
    """K_ego(3x3) y extrinsecos (N,4,4) world->cam."""
    p = paths(acc, seq, base)
    K = np.loadtxt(p['ego_intr'])
    ext = np.load(p['ego_extr'])
    return K, ext


def read_frame(video_path, frame_idx, rgb=True):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f'no abre video: {video_path}')
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not ret:
        raise IndexError(f'frame {frame_idx} no leido (video tiene {n})')
    if rgb:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def frame_to_maskidx(frame_idx):
    assert frame_idx % MASK_STRIDE == 0, f'frame {frame_idx} no es multiplo de {MASK_STRIDE} (sin mascara)'
    return frame_idx // MASK_STRIDE


def load_exo_mask_label(acc, seq, cam, mask_idx, label, target_size=None, base=BASE_DEFAULT):
    """Carga el labelmap de la mascara exo y devuelve binaria (uint8 0/255) del 'label'.
    Si target_size=(w,h), reescala (NEAREST) al tamanyo de la imagen RAW exo."""
    masks = np.load(paths(acc, seq, base)['seg'](cam))  # (N,h,w) labels
    lm = masks[mask_idx]
    binm = (lm == label).astype(np.uint8) * 255
    if target_size is not None:
        binm = cv2.resize(binm, target_size, interpolation=cv2.INTER_NEAREST)
    return binm
