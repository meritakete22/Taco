"""Analiza el dataset TACO: por cada acc, elige una seq con TODOS los artefactos necesarios
para correr el pipeline TACO (video exo+ego, mascaras, poses, malla, calibracion)."""
import os, json, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raiz del repo
import taco_io

BASE = taco_io.BASE_DEFAULT
CAM = '21218078'


def has(p):
    return os.path.exists(p)


def mesh_for(obj):
    num = int(obj.split('_')[-1])
    return os.path.join(BASE, 'object_models_released', f'{num:03d}_cm.obj')


def seq_ok(acc, seq):
    checks = {
        'exo': os.path.join(BASE, 'Allocentric_RGB_Videos', acc, seq, f'{CAM}.mp4'),
        'ego': os.path.join(BASE, 'Egocentric_RGB_Videos', acc, seq, 'color.mp4'),
        'masks': os.path.join(BASE, '2D_Segmentation', acc, seq, f'{CAM}_masks.npy'),
        'exo_calib': os.path.join(BASE, 'Allocentric_Camera_Parameters', acc, seq, 'calibration.json'),
        'ego_intr': os.path.join(BASE, 'Egocentric_Camera_Parameters', acc, seq, 'egocentric_intrinsic.txt'),
        'ego_extr': os.path.join(BASE, 'Egocentric_Camera_Parameters', acc, seq, 'egocentric_frame_extrinsic.npy'),
    }
    miss = [k for k, v in checks.items() if not has(v)]
    return miss


allo = os.path.join(BASE, 'Allocentric_RGB_Videos')
rows = []
for acc in sorted(os.listdir(allo)):
    accdir = os.path.join(allo, acc)
    if not os.path.isdir(accdir):
        continue
    chosen = None
    n_seq_total = 0
    for seq in sorted(os.listdir(accdir)):
        if not os.path.isdir(os.path.join(accdir, seq)):
            continue
        n_seq_total += 1
        miss = seq_ok(acc, seq)
        if miss:
            continue
        posedir = os.path.join(BASE, 'Object_Poses', acc, seq)
        if not os.path.isdir(posedir):
            continue
        poses = [os.path.splitext(f)[0] for f in os.listdir(posedir) if f.endswith('.npy')]
        targets = [t for t in poses if t.startswith('target_') and has(mesh_for(t))]
        if not targets:
            continue
        chosen = dict(seq=seq, targets=targets, all_objs=sorted(poses))
        break
    rows.append(dict(acc=acc, n_seqs=n_seq_total, chosen=chosen))

ready = [r for r in rows if r['chosen']]
print(f"=== {len(ready)}/{len(rows)} acc con seq lista ===\n")
for r in rows:
    if r['chosen']:
        c = r['chosen']
        print(f"OK   {r['acc']:32s} seq={c['seq']}  targets={c['targets']}")
    else:
        print(f"--   {r['acc']:32s} (sin seq completa; {r['n_seqs']} seqs)")
print("\n=== JSON ===")
print(json.dumps(ready, ensure_ascii=False))
