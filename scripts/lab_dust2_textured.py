"""Полная текстурированная модель только для локального просмотра Rerun."""
import argparse
import io
import json
from pathlib import Path
import shutil
import struct
import tempfile

from PIL import Image

from lab_rerun import ROOT


def pack(source, destination, size):
    """Вложить уменьшенные PNG и нетронутый буфер модели в один GLB."""
    doc = json.loads(source.read_text())
    buffer, = doc["buffers"]
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["attributes"] = {name: index for name, index in primitive["attributes"].items()
                                       if not name.startswith("_")}
    with tempfile.TemporaryFile() as images:
        for image in doc["images"]:
            with Image.open(source.parent / image.pop("uri")) as texture:
                texture.thumbnail((size, size), Image.Resampling.LANCZOS)
                content = io.BytesIO()
                texture.save(content, "PNG", compress_level=3)
            offset = buffer["byteLength"] + images.tell()
            payload = content.getvalue()
            image.update(bufferView=len(doc["bufferViews"]), mimeType="image/png")
            doc["bufferViews"].append({"buffer":0, "byteOffset":offset, "byteLength":len(payload)})
            images.write(payload + bytes(-len(payload)%4))
        binary = source.parent / buffer.pop("uri")
        original = buffer["byteLength"]
        buffer["byteLength"] += images.tell()
        content = json.dumps(doc,separators=(",",":")).encode()
        content += b" " * (-len(content)%4)
        with destination.open("wb") as stream:
            stream.write(struct.pack("<4sIII4s",b"glTF",2,28+len(content)+buffer["byteLength"],len(content),b"JSON"))
            stream.write(content)
            stream.write(struct.pack("<I4s",buffer["byteLength"],b"BIN\0"))
            with binary.open("rb") as data:
                assert binary.stat().st_size==original and original%4==0
                shutil.copyfileobj(data,stream)
            images.seek(0)
            shutil.copyfileobj(images,stream)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,default=128)
    parser.add_argument("--source",type=Path,default=ROOT.parent/"assets/dust2/raw/de_dust2.gltf")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/rerun/dust2-textured.glb")
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    pack(args.source,args.output,args.size)
    print(args.output)


if __name__=="__main__":
    main()
