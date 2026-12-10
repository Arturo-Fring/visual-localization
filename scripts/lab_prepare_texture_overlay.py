#!/usr/bin/env python3
"""Исправить ссылки DAE на существующие photos в отдельном каталоге ресурсов."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.research.scene_catalog import missing_collada_textures


def prepare(source: Path, output: Path) -> dict:
    """Копировать только модели с ошибками путей, остальные связать ссылками.

    Исходные ассеты и системный ROS workspace остаются неизменными.
    Исправляются только ссылки на существующие оригинальные фотографии.
    """
    source, output = source.resolve(), output.resolve()
    if output.exists():
        manifest = output/'manifest.json'
        if not manifest.is_file():
            raise FileExistsError('Незавершённый overlay; нужен новый каталог')
        result = json.loads(manifest.read_text())
        if result['source'] != str(source):
            raise ValueError('Overlay создан для другого источника')
        for item in result['changes']:
            for key in ['source', 'prepared']:
                if hash_file(Path(item[key])) != item[key+'_sha256']:
                    raise ValueError('Изменились ассеты overlay')
        return result
    (output/'models').mkdir(parents=True)
    changes, unresolved = [], []
    for model in sorted((source/'models').iterdir()):
        if not model.is_dir():
            continue
        broken = {mesh: missing_collada_textures(mesh) for mesh in model.rglob('*')
                  if mesh.suffix.lower() == '.dae'}
        for mesh, refs in broken.items():
            unresolved.extend({'mesh':str(mesh),'reference':ref} for ref in refs
                              if not (source/'photos'/Path(ref).name).is_file())
        broken = {mesh: [ref for ref in refs if (source/'photos'/Path(ref).name).is_file()]
                  for mesh, refs in broken.items()}
        broken = {mesh: refs for mesh, refs in broken.items() if refs}
        destination = output/'models'/model.name
        if not broken:
            destination.symlink_to(model, target_is_directory=True)
            continue
        shutil.copytree(model, destination)
        for mesh, refs in broken.items():
            target = destination/mesh.relative_to(model)
            text = target.read_text()
            for reference in refs:
                photo = source/'photos'/Path(reference).name
                if not photo.is_file():
                    raise FileNotFoundError(photo)
                text = text.replace(reference, str(photo))
            target.write_text(text)
            changes.append({'source':str(mesh),'source_sha256':hash_file(mesh),
                            'prepared':str(target),'prepared_sha256':hash_file(target),
                            'references':refs})
    result = {'source':str(source),'resource_root':str(output),'changes':changes,
              'source_assets_modified':False, 'unresolved':unresolved}
    write_json(output/'manifest.json',result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();print(len(prepare(a.source,a.output)['changes']),'DAE paths repaired')
