"""Crop the ds005616 T1w images and labels below the skull (12 mm above the highest vertebra) and to the body box; pack in parts."""
import os, json, glob, tarfile, numpy as np, nibabel as nib
files = [l.strip() for l in open('.github/fetch/t1/files.txt') if l.strip()]
os.makedirs('out/t1', exist_ok=True); summ = {}
for t in [f for f in files if f.endswith('_T1w.nii.gz') and not f.startswith('derivatives')]:
    s = t.split('/')[0]
    try:
        im = nib.as_closest_canonical(nib.load('raw/' + t))
        L = np.asarray(nib.as_closest_canonical(nib.load(f'raw/derivatives/labels/{s}/anat/{s}_T1w_label-spine_dseg.nii.gz')).dataobj).astype(np.int16)
        if L.shape != im.shape: summ[s] = {'skip': 'shape'}; continue
        vz = np.where(np.isin(L, np.arange(11, 51)).any((0, 1)))[0]
        top = min(im.shape[2], int(vz.max() + 12 / abs(im.affine[2, 2])) + 1)
        bp = f'raw/derivatives/labels/{s}/anat/{s}_T1w_label-body.nii.gz'
        I = np.asarray(im.dataobj)
        B = np.asarray(nib.as_closest_canonical(nib.load(bp)).dataobj)[:, :, :top] > 0 if os.path.exists(bp) else I[:, :, :top] > np.percentile(I, 60)
        xs = np.where(B.any((1, 2)))[0]; ys = np.where(B.any((0, 2)))[0]
        x0, x1 = max(0, xs.min() - 5), min(im.shape[0], xs.max() + 6); y0, y1 = max(0, ys.min() - 5), min(im.shape[1], ys.max() + 6)
        def crop(img):
            a = np.asarray(img.dataobj)[x0:x1, y0:y1, :top]
            aff = img.affine.copy(); aff[:3, 3] = img.affine[:3, :3] @ [x0, y0, 0] + img.affine[:3, 3]
            return nib.Nifti1Image(a, aff, img.header)
        nib.save(crop(im), f'out/t1/{s}_T1w.nii.gz')
        for suf in ['label-spine_dseg', 'label-canal_seg', 'label-CSF_seg', 'label-SC_seg', 'label-body']:
            q = f'raw/derivatives/labels/{s}/anat/{s}_T1w_{suf}.nii.gz'
            if os.path.exists(q):
                g = nib.as_closest_canonical(nib.load(q))
                if g.shape == im.shape: nib.save(crop(g), f'out/t1/{s}_T1w_{suf}.nii.gz')
        summ[s] = {'shape': [int(x1 - x0), int(y1 - y0), int(top)], 'zooms': [float(z) for z in im.header.get_zooms()[:3]], 'labels': [int(x) for x in np.unique(L)]}
    except Exception as e:
        summ[s] = {'skip': repr(e)}
    print(s, summ[s], flush=True)
json.dump(summ, open('out/t1_summary.json', 'w'), indent=1)
# parts under 1.8 GB
parts, cur, size = [], [], 0
for f in sorted(glob.glob('out/t1/*')):
    sz = os.path.getsize(f)
    if cur and size + sz > 1.8e9: parts.append(cur); cur, size = [], 0
    cur.append(f); size += sz
if cur: parts.append(cur)
for i, p in enumerate(parts):
    with tarfile.open(f'out/wholespine_t1_part{i}.tar', 'w') as tf:
        for f in p: tf.add(f, arcname='t1/' + os.path.basename(f))
    print('part', i, sum(os.path.getsize(f) for f in p) / 1e6, 'MB')
