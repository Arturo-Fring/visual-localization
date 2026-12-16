#!/usr/bin/env bash
set -eu
mkdir -p .lab/survey_lab/tum
cd .lab/survey_lab/tum
for id in 1_desk 1_desk2 1_room 3_sitting_xyz 3_walking_xyz; do
    name=rgbd_dataset_freiburg$id
    if [[ ! -e "$name/complete" ]]; then
        curl -fLsS --retry 3 -C - "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg${id%%_*}/$name.tgz" -o "$name.tgz"
        tar -xzf "$name.tgz"
        touch "$name/complete"
    fi
    sha256sum "$name.tgz"
done
cd ..
repo=https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master
curl -fsSL "$repo/deploy.prototxt" -o deploy.prototxt
curl -fsSL "$repo/mobilenet_iter_73000.caffemodel" -o mobile.caffemodel
sha256sum deploy.prototxt mobile.caffemodel
