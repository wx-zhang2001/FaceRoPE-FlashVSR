"""Optional asset installer. Resolve snapshots before fetching selected files. Never replace weights."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from face_adapter.planning import save_json


def locate(names, suffix):
    matches = [n for n in names if ('/'+n.lower()).endswith('/'+suffix.lower())]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one file matching {suffix}. Inspect upstream layout.')
    return matches[0]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flash-root', type=Path)
    p.add_argument('--face-root', type=Path)
    p.add_argument('--plan', action='store_true', help='List matching assets without downloading them')
    args = p.parse_args()
    if not args.flash_root and not args.face_root:
        p.error('Pick at least one asset root')
    groups = []
    if args.flash_root:
        groups.append((args.flash_root, 'ruchangyao/FlashVSR_plus', 'model',
                       {name:'ckpts/'+name for name in ['turbo/dit.safetensors',
                         'turbo/lq_proj_in.safetensors','TCDecoder.ckpt']}))
    if args.face_root:
        groups.append((args.face_root, 'Zidu-Wang/3DDFA-V3', 'dataset',
                       {'assets/'+n:'DDFAV3/'+n for n in ['net_recon.pth','face_model.npy',
                                                           'similarity_Lm3D_all.mat']}))
        folder = 'insightface_models/models/buffalo_l/'
        groups.append((args.face_root, 'immich-app/buffalo_l', 'model',
                       {'detection/model.onnx':folder+'det_10g.onnx',
                        'recognition/model.onnx':folder+'w600k_r50.onnx'}))
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    for root, repo, kind, mapping in groups:
        revision = api.repo_info(repo_id=repo, repo_type=kind).sha
        files = api.list_repo_files(repo_id=repo, repo_type=kind, revision=revision)
        records = []
        for suffix, local in mapping.items():
            remote = locate(files, suffix)
            target = root/local
            print(repo, revision, remote, '->', target, flush=True)
            if args.plan:
                continue
            if target.exists():
                if not target.is_file() or not target.stat().st_size:
                    raise ValueError('Invalid existing asset: '+str(target))
                records.append(dict(path=local, sha256=sha(target), origin='pre-existing'))
                continue
            src = hf_hub_download(repo_id=repo, repo_type=kind, revision=revision, filename=remote)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                copy = Path(scratch)/'asset'
                shutil.copyfile(src, copy)
                target.hardlink_to(copy)
            records.append(dict(path=local, sha256=sha(target), origin=repo, source=remote, revision=revision))
        if not args.plan:
            save_json(root/('facerope-'+repo.split('/')[-1]+'.json'), records)


if __name__ == '__main__':
    main()
