#!/usr/bin/env python3
"""Offline inference with already installed DINOv2 weights; no implicit download."""
from __future__ import annotations
import argparse
from importlib import metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uirs.research.lab import hash_file,write_json


def main() -> None:
    import torch
    import cv2
    from PIL import Image
    from torchvision import transforms
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    hub=Path.home()/'.cache/torch/hub'
    weights=hub/'checkpoints/dinov2_vits14_pretrain.pth'
    source=hub/'facebookresearch_dinov2_main'
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    model=torch.hub.load(str(source),'dinov2_vits14',source='local',pretrained=False)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    model=model.eval().to(device)
    preprocess=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    with Image.open(args.image) as image:
        tensor=preprocess(image.convert('RGB')).unsqueeze(0).to(device)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    begin=time.monotonic()
    with torch.inference_mode():
        descriptors=model(tensor)
    if device=='cuda': torch.cuda.synchronize()
    elapsed=time.monotonic()-begin
    assert tuple(descriptors.shape)==(1,384) and torch.isfinite(descriptors).all()
    array=descriptors.cpu().numpy()
    import numpy as np
    np.save(args.output/'descriptor.npy',array)
    gray=cv2.imread(str(args.image),cv2.IMREAD_GRAYSCALE)
    keypoints,local=cv2.ORB_create(nfeatures=500).detectAndCompute(gray,None)
    report={'status':'smoke_passed','model':'dinov2_vits14','device':device,
            'shape':list(array.shape),'input_image':str(args.image),'input_sha256':hash_file(args.image),
            'weights':str(weights),'weights_sha256':hash_file(weights),'hubconf_sha256':hash_file(source/'hubconf.py'),
            'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'opencv':cv2.__version__,
            'forward_seconds':elapsed,'peak_torch_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
            'orb_keypoints':len(keypoints),'note':'Functional checks only; no localization accuracy measured.'}
    write_json(args.output/'result.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
