"""CPU correspondence search. Coordinates live on the normalized mean face, not in the image."""
import numpy as np
from scipy.ndimage import distance_transform_cdt, gaussian_filter
from scipy.spatial import cKDTree


def cells(x, step):
    h, w = x.shape[:2]
    return x.reshape(h//step, step, w//step, step, -1).transpose(0,2,1,3,4).reshape(
        h//step, w//step, step*step, -1)


def pool_xyz(xyz, mask, step):
    # The renderer multiplies XYZ by visibility before bilinear warp-back.
    # Recover the weighted mean without a second multiplication by the soft mask.
    coverage = cells(mask, step).mean(2)
    pos = cells(xyz, step).mean(2) / np.maximum(coverage, 1e-6)
    return pos.astype(np.float32), coverage[...,0]


def make_reference(rgb, xyz, mask):
    """One key and three signed 4x4 luminance residual patches per visible reference cell."""
    if rgb.shape[:2] != xyz.shape[:2] or any(i % 4 for i in rgb.shape[:2]):
        raise ValueError("Reference and rendered coordinates must share a multiple-of-four grid")
    pos, coverage = pool_xyz(xyz, mask, 4)
    valid = (coverage >= .90) & np.isfinite(pos).all(-1)
    if valid.sum() < 8:
        raise ValueError("Insufficient visible reference surface")
    lum = np.asarray(rgb, np.float32) @ np.array([.299,.587,.114], np.float32) / 255.
    scales = [lum] + [gaussian_filter(lum, s) for s in (.8, 1.6, 3.2)]
    low = cells(scales[2], 4)[valid,...,0]
    struct = (low - low.mean(-1, keepdims=True)) / (.015 + low.std(-1, keepdims=True))
    values = np.stack([cells(a-b,4)[valid,...,0] for a,b in zip(scales, scales[1:])], 1)
    return dict(pos=pos[valid], key=struct.astype('f'), value=(values*12).astype('f'),
                area=float((mask>.5).sum()))


def build_tree(ref):
    return cKDTree(ref['pos'])


def match_surface(xyz, mask, ref, tree, confidence=1., k=8, radius=.10):
    """Preselect only local visible XYZ neighbors. No Nvideo x Nreference tensor."""
    mask = np.asarray(mask, dtype='f').reshape(xyz.shape[:2])
    if min(mask.shape) < 16 or any(s % 2 for s in mask.shape):
        raise ValueError("Use an even-aligned ROI of at least 16x16")
    pos, coverage = pool_xyz(xyz, mask, 2)
    # Conv kernels cover a square footprint, including corner pixels.
    d = distance_transform_cdt(np.pad(mask > .8, 1), metric='chessboard')[1:-1,1:-1]
    margin = cells(d, 2)[...,0].min(-1)
    # Three 3x3 convolutions follow the hook. Reserve another three pixels for
    # loss evaluation on local crops so the padded crop boundary cannot leak in.
    keep = (coverage>.95) & (margin>3) & np.isfinite(pos).all(-1)
    keep[:3,:] = keep[-3:,:] = False
    keep[:,:3] = keep[:,-3:] = False
    ij = np.flatnonzero(keep)
    if not len(ij) or confidence <= 0:
        return None
    q = pos.reshape(-1,3)[ij]
    dist, ids = tree.query(q, k=list(range(1, min(k,len(ref['pos']))+1)))
    ok = dist[:,0] < radius
    if not ok.any():
        return None
    ratio = np.sqrt(float((mask>.5).sum()) / max(1.,ref['area']))
    # Suppress bands finer than the estimated output sampling footprint.
    bands = np.clip(ratio * np.array([1.2,2.4,4.8]) - .2, 0.,1.)
    trust = np.clip((margin.ravel()[ij]-3)/5,0.,1.) * np.clip(confidence,0.,1.)
    trust *= np.clip(1.-(dist[:,0]/radius)**2,0.,1.)
    return dict(indices=ij[ok].astype('int64'), xyz=q[ok], neighbors=ids[ok].astype('int32'),
                distance=dist[ok].astype('f'), trust=trust[ok].astype('f'),
                bands=bands.astype('f'), mask=mask>.5)


def roi_box(bbox, height, width, pad=.16):
    x,y,r,b=map(float,bbox)
    p=max(10.,pad*max(r-x,b-y))
    return max(0,2*int((x-p)//2)), max(0,2*int((y-p)//2)), min(width//2*2,2*int(np.ceil((r+p)/2))), min(height//2*2,2*int(np.ceil((b+p)/2)))


def associate(scores, threshold=.32, margin=.06):
    """Require mutual best match and reject both row and column ambiguities."""
    scores=np.asarray(scores,dtype=float)
    if scores.ndim != 2 or not scores.size:
        return []
    out=[]
    for person,row in enumerate(scores):
        idx=int(row.argmax())
        score=row[idx]
        if not np.isfinite(score) or score<threshold:
            continue
        other=max(np.delete(row,idx).max(initial=-np.inf),
                  np.delete(scores[:,idx],person).max(initial=-np.inf))
        if score > other and score-other >= margin:
            out.append((person,idx,float(score)))
    return out


def reject_overlap(items, height, width):
    """Remove conflicting cells before injection. An ambiguous pixel belongs to neither identity."""
    if len(items)<2:
        return items
    counts=np.zeros((height//2,width//2),np.int32)
    for obs in items:
        x,y,r,b=obs['box']
        counts[y//2:b//2,x//2:r//2]+=cells(obs['mask'],2)[...,0].any(2)
    result=[]
    for obs in items:
        x,y,r,b=obs['box']
        keep=counts[y//2:b//2,x//2:r//2].ravel()[obs['indices']]==1
        if keep.any():
            out=obs.copy()
            for field in ('indices','neighbors','xyz','distance','trust'):
                out[field]=obs[field][keep]
            result.append(out)
    return result



def support_stats(frames):
    """Return valid candidate statistics per query (including singletons)."""
    counts=[]
    for f in frames:
        d=f['distance']
        if hasattr(d, 'detach'):
            d=d.detach().cpu().numpy()
        counts.append((d<.10).sum(axis=1))
    if not counts:
        return dict(queries=0,mean_keys=0.,multi_key_fraction=0.)
    a=np.concatenate(counts)
    return dict(queries=int(a.size),mean_keys=float(a.mean()),multi_key_fraction=float((a>=2).mean()))
