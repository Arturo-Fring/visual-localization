"""Имена собранных карт и производных записей. Исходный ROOM только для чтения."""

from pathlib import Path

from room_data import bundle

BASE = Path(".lab/studio")
SCENES = ("office", "apartment_0", "court")
BUILDS = {
    "joint": ("joint", "apartment_0"),
    "joint-office": ("joint", "office"),
    "survey": ("survey", "apartment_0"),
    "office": ("stereo", "office"),
    "replica": ("stereo", "apartment_0"),
    "dust": ("dust", "court"),
    "office-d": ("sensor", "office"),
    "replica-d": ("sensor", "apartment_0"),
    "replica-m": ("sfm", "apartment_0"),
}


def paths(key):
    mode, site = BUILDS[key]
    return bundle(mode, site), BASE / key, mode, site
