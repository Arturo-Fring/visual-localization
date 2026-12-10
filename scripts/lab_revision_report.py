#!/usr/bin/env python3
"""Сохранить компактные доказательства выполненной ревизии без исходных RGB-D."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.lab_scene_preview import summarize_capture
from uirs.research.lab import write_json, hash_file


def collect(output: Path) -> dict:
    """Собрать измеренные статусы, карты, признаки и примеры содержательных кадров."""
    output.mkdir(parents=True,exist_ok=True)
    results = {}
    jobs = ['revision-bookstore-reference-0','revision-bookstore-reference-1',
            'revision-bookstore-query-0','revision-aws-hospital','revision-aws-small-warehouse',
            'revision-clearpath-office','revision-3dgems-office-small-clean',
            'revision-house-reference','revision-house-query']
    montage = Image.new('RGB',(960,len(jobs)*204),'white')
    draw = ImageDraw.Draw(montage)
    for index, name in enumerate(jobs):
        checkpoint=json.loads((ROOT/'.lab/queue'/name/'checkpoint.json').read_text())
        capture=Path(checkpoint['attempt'])/'capture'
        preview=summarize_capture(capture,ROOT/'.lab/revision/previews'/name)
        camera=json.loads((capture/'camera.json').read_text())
        rows=json.loads((capture/'observations.json').read_text())
        status=json.loads((capture/'status.json').read_text())
        results[name]={'capture':str(capture),'queue_status':checkpoint['status'],
                       'capture_status':status['status'],'views':len(rows),
                       'all_views_nonblank':preview['all_views_nonblank'],
                       'min_valid_depth_fraction':min(r['valid_depth_fraction'] for r in preview['views']),
                       'min_rgb_std':min(r['rgb_std'] for r in preview['views']),
                       'principal_point':[camera['K'][2],camera['K'][5]],
                       'config_sha256':hash_file(capture/'config.json'),
                       'camera_sdf_sha256':hash_file(capture/'camera.sdf'),
                       'peak_sampled_container_rss_sum_bytes':status.get('peak_sampled_container_rss_sum_bytes')}
        draw.text((4,index*204+3),name,fill='black')
        for column,frame_index in enumerate(np.linspace(0,len(rows)-1,4,dtype=int)):
            with Image.open(capture/rows[frame_index]['rgb']) as source:
                montage.paste(source.resize((240,180)),(column*240,index*204+24))
    montage.save(output/'scene-samples.jpg',quality=90)
    write_json(output/'captures.json',results)
    for scene in ['bookstore','house']:
        for name in ['summary.json','free-space-plan.png','free_space2d.npz']:
            shutil.copyfile(ROOT/f'.lab/revision/{scene}-map'/name,output/f'{scene}-{name}')
        for name in ['results.json','voxel_iou.npz']:
            shutil.copyfile(ROOT/f'.lab/revision/{scene}-graphs'/name,output/f'{scene}-graph-{name}')
        shutil.copyfile(ROOT/f'.lab/revision/{scene}-dataset/audit.json',output/f'{scene}-split-audit.json')
        shutil.copyfile(ROOT/f'.lab/revision/{scene}-features/model.json',output/f'{scene}-model.json')
        result=json.loads((output/f'{scene}-localization.json').read_text())
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for axis,(name,record) in zip(axes,result.items()):
            image=axis.imshow(record['confusion'],cmap='Blues',vmin=0)
            axis.set(title=f"{name}: {record['selected_count']} refs, Top-1={record['topk']['1']:.3f}",
                     xlabel='Predicted region',ylabel='Query region')
            fig.colorbar(image,ax=axis)
        fig.tight_layout();fig.savefig(output/f'{scene}-confusion.png',dpi=140);plt.close(fig)
    shutil.copyfile(ROOT/'.lab/revision/bookstore-bank/protocol.json',output/'bookstore-protocol.json')
    shutil.copyfile(ROOT/'.lab/prepared/small-house-revision-v2/manifest.json',output/'small-house-texture-overlay.json')
    for name in ['regions.png','regions.json','observation-partitions.json']:
        source=ROOT/'.lab/revision/bookstore-partitions'/name
        if source.exists():shutil.copyfile(source,output/name)
    return results


if __name__ == '__main__':
    collect(ROOT/'docs/lab_evidence/2026-12-10/revision')
