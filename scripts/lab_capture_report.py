#!/usr/bin/env python3
"""Evaluate an exported simulation capture; GT is never a localizer input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from exp022_survey_house import collect_survey, choose_frames, make_contact_sheet, read_csv
from uirs.research.lab import hash_file, write_json


def evaluate_capture(capture: Path, output: Path) -> dict:
    """Nearest GT within 0.25 s is an evaluation alignment, not interpolation.

    Nonconstant pixels prove the renderer emitted an image, not that the image
    contains useful localization texture. Trajectory length is sampled GT arc
    length and includes simulator jitter; it is not commanded travel distance.
    """
    import numpy as np
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    status = json.loads((capture/'status.json').read_text())
    if status['status'] != 'passed':
        raise ValueError('Capture did not finish successfully')
    session = Path(status['session'])
    output.mkdir(parents=True, exist_ok=False)
    report, aligned, gt = collect_survey(session)
    report['experiment'] = 'Automatic first_room acquisition functional check'
    report['note'] = 'GT for acquisition evaluation only; not localization accuracy or room coverage.'
    pixels = []
    for row in read_csv(session/'derived/frames.csv'):
        path = session/row['image_path']
        with Image.open(path) as image:
            array = np.asarray(image.convert('RGB'))
        pixels.append({'file':row['image_path'],'sha256':hash_file(path),
                       'width':array.shape[1],'height':array.shape[0],
                       'std_pixel':float(array.std()),'min':int(array.min()),'max':int(array.max())})
    report['frames_nonconstant'] = sum(p['std_pixel'] > 0 for p in pixels)
    report['frame_pixels'] = pixels
    report['sensor_topics'] = json.loads((capture/'sensor-topics.json').read_text())
    report['capture_status'] = status
    report['session'] = str(session)
    report['camera_info_sha256'] = hash_file(session/'derived/camera_info.json')
    make_contact_sheet(session,choose_frames(aligned,8),output/'contact-sheet.png')
    fig, ax = plt.subplots(figsize=(6,5))
    ax.plot([float(g['x']) for g in gt],[float(g['y']) for g in gt],'.-',markersize=2)
    ax.set(xlabel='World x (m)',ylabel='World y (m)',title='first_room: evaluation-only Gazebo trajectory')
    ax.axis('equal')
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output/'trajectory.png',dpi=160)
    plt.close(fig)
    write_json(output/'quality.json',report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = evaluate_capture(args.capture.resolve(),args.output.resolve())
    print(json.dumps({k:report[k] for k in ('camera_frames','frames_nonconstant',
                     'camera_frames_without_GT','path_length_GT_m')},indent=2))


if __name__ == '__main__':
    main()
