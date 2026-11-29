#!/usr/bin/env python3
"""Export installed metadata; unknown licenses remain explicit, never guessed."""
from __future__ import annotations
import argparse
from importlib import metadata
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    packages = []
    for dist in metadata.distributions():
        data = dist.metadata
        packages.append({'name':data['Name'], 'version':dist.version,
                         'license_expression':data.get('License-Expression'),
                         'license':data.get('License'),
                         'license_classifiers':[c for c in data.get_all('Classifier', []) if c.startswith('License')],
                         'project_urls':data.get_all('Project-URL', []),
                         'location':str(dist.locate_file(''))})
    args.output.write_text(json.dumps({'python':sys.version, 'executable':sys.executable,
                                      'packages':sorted(packages,key=lambda p:p['name'].lower())},
                                     indent=2)+'\n')


if __name__ == '__main__':
    main()
