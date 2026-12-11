#!/usr/bin/env python3
"""Compare cached RGB encoders on the fixed Bookstore places and routes."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from lab_litevloc import ROOT, read, sha

sys.path.insert(0, str(ROOT))
from uirs.research.lab import write_json
from uirs.workflows.image_descriptors import encode_dataset

DATA = ROOT / '.lab/bookstore-drive'
OUT = DATA / 'vpr-fixed-places'
HUB = Path.home() / '.cache/torch/hub'
CHECKPOINTS = HUB / 'checkpoints'
SPLITS = ('reference', 'dev', 'eval', 'graph')
MODELS = ('eigenplaces', 'mixvpr', 'boq', 'salad', 'megaloc', 'selavpr', 'dino-layout')


def mapping():
    published = ROOT / 'docs/lab_evidence/bookstore-topology/map.json'
    current = DATA / 'topology/map.json'
    if sha(current) != sha(published):
        raise ValueError('The current places differ from the committed Bookstore map')
    return read(published)


def prepare():
    """Index just the 75 map cameras and the three existing open RGB traversals."""
    m = mapping()
    root = OUT / 'index'
    root.mkdir(parents=True, exist_ok=True)
    observed = set()
    for split in SPLITS:
        folder = DATA / ('survey' if split == 'reference' else split)
        stamps = np.load(folder / 'inputs.npz')['stamps']
        if split == 'reference':
            stamps = stamps[m['keyframes']]
        rows = []
        for i, stamp in enumerate(stamps):
            path = folder / f'{stamp}.png'
            digest = sha(path)
            if digest in observed:
                raise ValueError(f'Duplicate RGB in fixed comparison: {path}')
            observed.add(digest)
            rows.append({'id': f'{split}/{i:03d}', 'stamp': int(stamp), 'rgb': str(path), 'rgb_sha256': digest})
        write_json(root / f'{split}.json', {'frames': rows})
    write_json(OUT / 'inputs.json', {
        'keyframes': len(m['keyframes']), 'places': len(m['centers']),
        'map_sha256': sha(DATA/'topology/map.json'),
        'physical_graph_sha256': sha(DATA/'map/edges_trav.txt'), 'covisibility_sha256': sha(DATA/'map/edges_covis.txt'),
        'rgb_index_sha256': {s: sha(root/f'{s}.json') for s in SPLITS},
    })


class Encode:
    def __init__(self, feature, transform, device):
        self.feature = feature
        self.transform = transform
        self.device = device

    def encode(self, images):
        import torch
        from torch.nn.functional import normalize
        with torch.inference_mode():
            tensor = torch.stack([self.transform(im) for im in images]).to(self.device)
            return normalize(self.feature(tensor).float(), dim=1).cpu().numpy()


def salad_model(source, weight):
    """Use the upstream SALAD aggregator and DINO blocks without training-only imports."""
    import torch
    from torch import nn
    sys.path.insert(0, str(source))
    from models.aggregators.salad import SALAD
    from models.backbones.dinov2 import DINOv2

    class OfflineDINO(DINOv2):
        def __init__(self):
            nn.Module.__init__(self)
            self.model = torch.hub.load(str(HUB/'facebookresearch_dinov2_main'), 'dinov2_vitb14',
                                        source='local', pretrained=False)
            self.num_channels = 768
            self.num_trainable_blocks = 4
            self.norm_layer = True
            self.return_token = True

    network = nn.Sequential(OfflineDINO(), SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256))
    state = torch.load(weight, map_location='cpu', weights_only=True)
    # The published checkpoint keys are backbone.* / aggregator.*.
    if 'state_dict' in state:
        state = state['state_dict']
    network.load_state_dict({k.replace('backbone.', '0.', 1) if k.startswith('backbone.')
                             else k.replace('aggregator.', '1.', 1): v for k,v in state.items()}, strict=True)
    return network


def load(model_name, device):
    import torch
    from torchvision import transforms as tf
    torch.set_num_threads(2)
    norm = tf.Normalize((.485, .456, .406), (.229, .224, .225))
    sources = ROOT/'.lab/sources'
    downloads = ROOT/'.lab/downloads'
    if model_name == 'eigenplaces':
        from uirs.methods.vpr import ResNetGeMEncoder
        source = HUB/'gmberton_eigenplaces_main/eigenplaces_model'
        weight = CHECKPOINTS/'ResNet18_512_eigenplaces.pth'
        adapter = ResNetGeMEncoder(weight, source)
        model, transform, shape = adapter.model, adapter.transform, [240, 320]
        code = {'layers.py': sha(source/'layers.py')}
    elif model_name == 'mixvpr':
        from uirs.models.mixvpr_local import MixVPRLocal
        source, weight = sources/'MixVPR', downloads/'mixvpr-resnet50-512/model.ckpt'
        adapter = MixVPRLocal(source, weight)
        model, transform, shape = adapter.model, adapter.transform, [320, 320]
        code = {'mixvpr.py': sha(source/'models/aggregators/mixvpr.py')}
    elif model_name == 'boq':
        from uirs.models.boq_local import BoQLocal
        source, weight = sources/'Bag-of-Queries', downloads/'boq-resnet50/resnet50_16384.pth'
        adapter = BoQLocal(source, weight)
        model, transform, shape = adapter.model, adapter.transform, [384, 384]
        code = {'boq.py': sha(source/'src/boq.py'), 'hubconf.py': sha(source/'hubconf.py')}
    elif model_name == 'salad':
        source, weight = HUB/'serizba_salad_main', CHECKPOINTS/'dino_salad.ckpt'
        model, shape = salad_model(source, weight), [322, 322]
        transform = tf.Compose([tf.Resize(tuple(shape)), tf.ToTensor(), norm])
        code = {'salad.py': sha(source/'models/aggregators/salad.py')}
    elif model_name == 'megaloc':
        from safetensors.torch import load_file
        source = HUB/'gmberton_MegaLoc_main'
        weight = Path.home()/'.cache/huggingface/hub/models--gberton--MegaLoc/snapshots/a0f34722c4297ff787e022433799250180860af7/model.safetensors'
        sys.path.insert(0, str(source))
        from megaloc_model import MegaLoc
        model, shape = MegaLoc(), [322, 322]
        model.load_state_dict(load_file(weight), strict=True)
        transform = tf.Compose([tf.ToTensor(), norm, tf.Resize(tuple(shape), antialias=True)])
        code = {'megaloc_model.py': sha(source/'megaloc_model.py')}
    elif model_name == 'dino-layout':
        source, weight = HUB/'facebookresearch_dinov2_main', CHECKPOINTS/'dinov2_vits14_pretrain.pth'
        model = torch.hub.load(str(source), 'dinov2_vits14', source='local', pretrained=False)
        model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
        shape = [238, 322]  # 17 by 23 patch tokens, close to the native camera aspect ratio.
        transform = tf.Compose([tf.Resize(tuple(shape), antialias=True), tf.ToTensor(), norm])
        code = {'vision_transformer.py': sha(source/'dinov2/models/vision_transformer.py')}
    else:
        from uirs.models.selavpr_local import load_model
        if device != 'cuda':
            raise ValueError('The existing SelaVPR adapter uses CUDA')
        source, weight = sources/'SelaVPR', downloads/'selavpr/selavpr_msls.pth'
        model, shape = load_model(source, weight), [224, 224]
        transform = tf.Compose([tf.Resize(tuple(shape)), tf.ToTensor(), norm])
        code = {'network.py': sha(source/'network.py')}
    model = model.to(device).eval()
    if model_name in ('eigenplaces', 'mixvpr', 'boq', 'selavpr'):
        def feature(tensor):
            if model_name == 'eigenplaces':
                return model.aggregation(model.backbone(tensor))
            if model_name == 'mixvpr':
                return model.aggregator(model.backbone(tensor))
            if model_name == 'boq':
                return model(tensor)[0]
            return model(tensor)[1]
    elif model_name == 'dino-layout':
        from torch.nn import functional as F

        def feature(tensor):
            tokens = model.forward_features(tensor)['x_norm_patchtokens']
            grid = tokens.transpose(1,2).reshape(len(tensor), 384, 17, 23)
            pooled = F.adaptive_avg_pool2d(grid, (2,2)).flatten(2)
            return F.normalize(pooled, dim=1).flatten(1)
    else:
        feature = model
    identity = {'model': model_name, 'weights_sha256': sha(weight), 'source_sha256': code,
                'resize_hw': shape, 'device': device, 'torch': torch.__version__,
                'adapter_sha256': sha(Path(__file__)), 'transform': str(transform)}
    return Encode(feature, transform, device), identity


def checked_descriptor_cache(model, splits):
    root = OUT / model
    completed = read(root/'completed.json')
    if completed['model_sha256'] != sha(root/'model.json'):
        raise ValueError(f'{model}: model manifest changed')
    for split in splits:
        index = OUT/'index'/f'{split}.json'
        record = read(root/f'{split}.json')
        if record['input_sha256'] != sha(index) or record['descriptors_sha256'] != sha(root/f'{split}.npy'):
            raise ValueError(f'{model}/{split}: descriptor cache is stale or corrupted')
    return completed


def extract(args):
    output = OUT / args.model
    if (output/'cost.json').exists() and read(output/'model.json')['device'] == args.device:
        checked_descriptor_cache(args.model, SPLITS)
        print(args.model, 'verified existing extraction', flush=True)
        return
    import torch
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    encoder, identity = load(args.model, args.device)
    started = time.monotonic()
    summary = encode_dataset(OUT/'index', output, encoder, identity, splits=SPLITS)
    peak = float(torch.cuda.max_memory_allocated() / 2**20) if args.device == 'cuda' else None
    summary.update(peak_cuda_mib=peak, extraction_total_s=time.monotonic()-started)
    write_json(output/'cost.json', summary)
    print(args.model, summary, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('prepare')
    cache = sub.add_parser('extract')
    cache.add_argument('model', choices=MODELS)
    cache.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = cli.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        extract(args)


if __name__ == '__main__':
    main()
