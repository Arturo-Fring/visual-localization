"""Conservative 2-D robot clearance from explicit SDF collision geometry."""

from __future__ import annotations
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, LineString, Point


def pose_matrix(text: str | None) -> np.ndarray:
    values = np.array([float(x) for x in (text or "0 0 0 0 0 0").split()])
    if len(values) != 6 or not np.isfinite(values).all():
        raise ValueError("Invalid SDF pose")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def projected_obstacle(vertices: np.ndarray, radius: float):
    """Whole-object convex projection, inflated by footprint circumradius.

    Collision vertices outside the vertical robot slab [0.04,1.2] are ignored
    only if the WHOLE shape is outside. Projection is deliberately conservative:
    under-table clearance and concave holes may be rejected, never invented.
    """
    if len(vertices) == 0 or not np.isfinite(vertices).all():
        raise ValueError("Invalid collision vertices")
    if vertices[:, 2].max() <= 0.04 or vertices[:, 2].min() >= 1.2:
        return None
    return MultiPoint(vertices[:, :2]).convex_hull.buffer(radius, quad_segs=16)


def path_is_clear(points: list[list[float]], obstacles: list) -> bool:
    line = LineString(points) if len(points) > 1 else Point(points[0])
    return not any(line.intersects(obstacle) for obstacle in obstacles)


def projected_surfaces(triangles: np.ndarray, radius: float):
    """Clip each collision triangle to robot height, then buffer its XY projection.

    Unlike a whole-mesh hull, this preserves gaps between disconnected walls.
    Inflation covers surface contact; interior occupancy of a solid must still
    be excluded by route initialization outside solids and continuous paths.
    """
    from shapely.ops import unary_union

    polygons = []
    for triangle in triangles:
        vertices = list(triangle)
        for height, sign in ((0.04, 1), (1.2, -1)):
            clipped = []
            for first, second in zip(vertices, vertices[1:] + vertices[:1]):
                inside_a = sign * (first[2] - height) > 0
                inside_b = sign * (second[2] - height) > 0
                if inside_a:
                    clipped.append(first)
                if inside_a != inside_b:
                    clipped.append(
                        first
                        + (second - first)
                        * (height - first[2])
                        / (second[2] - first[2])
                    )
            vertices = clipped
            if not vertices:
                break
        if vertices:
            polygons.append(MultiPoint(np.array(vertices)[:, :2]).convex_hull)
    if not polygons:
        return None
    return (
        unary_union(polygons).buffer(radius, quad_segs=16)
        if radius
        else unary_union(polygons)
    )


def collision_shapes(world: Path, models: Path) -> tuple[list[dict], set[Path]]:
    """Resolve nested model/include/link/collision transforms; no visual meshes."""
    import collada

    shapes = []
    files = {world.resolve()}

    def resolve(uri: str) -> Path:
        if not uri.startswith("model://"):
            raise ValueError("Unsupported collision URI " + uri)
        path = (models / uri[len("model://") :]).resolve()
        if not path.is_relative_to(models.resolve()):
            raise ValueError("Model path escapes source")
        return path

    def geometry_vertices(geometry: ET.Element) -> np.ndarray:
        mesh = geometry.find("mesh")
        if mesh is not None:
            path = resolve(mesh.findtext("uri"))
            files.add(path)
            dae = collada.Collada(str(path))
            if dae.assetInfo.upaxis != "Z_UP":
                raise ValueError(
                    "Unsupported COLLADA up axis " + str(dae.assetInfo.upaxis)
                )
            chunks = []
            if dae.scene is None:
                raise ValueError("COLLADA scene absent")
            for bound in dae.scene.objects("geometry"):
                for primitive in bound.primitives():
                    triangles = (
                        primitive.triangleset()
                        if hasattr(primitive, "triangleset")
                        else primitive
                    )
                    chunks.append(np.asarray(triangles.vertex)[triangles.vertex_index])
            unit = dae.assetInfo.unitmeter or 1
            scale = np.array(
                [float(x) for x in mesh.findtext("scale", "1 1 1").split()]
            )
            return np.concatenate(chunks) * unit * scale
        box = geometry.find("box")
        if box is not None:
            size = np.array([float(x) for x in box.findtext("size").split()]) / 2
            vertices = (
                np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
                * size
            )
            from scipy.spatial import ConvexHull

            return vertices[ConvexHull(vertices).simplices]
        sphere = geometry.find("sphere")
        cylinder = geometry.find("cylinder")
        if sphere is not None or cylinder is not None:
            primitive = sphere if sphere is not None else cylinder
            radius = float(primitive.findtext("radius"))
            half_height = (
                radius
                if sphere is not None
                else float(primitive.findtext("length")) / 2
            )
            vertices = np.array(
                [
                    [x, y, z]
                    for x in (-radius, radius)
                    for y in (-radius, radius)
                    for z in (-half_height, half_height)
                ]
            )
            from scipy.spatial import ConvexHull

            return vertices[ConvexHull(vertices).simplices]
        raise ValueError(
            "Unsupported collision geometry "
            + ET.tostring(geometry, encoding="unicode")
        )

    def visit(model: ET.Element, parent: np.ndarray, name: str, depth: int = 0) -> None:
        if depth > 8:
            raise ValueError("Nested model depth exceeded")
        transform = parent @ pose_matrix(model.findtext("pose"))
        for include in model.findall("include"):
            directory = resolve(include.findtext("uri"))
            config = directory / "model.config"
            files.add(config)
            sdf_name = ET.parse(config).getroot().findtext("sdf")
            path = directory / sdf_name
            files.add(path)
            child = ET.parse(path).getroot().find("model")
            visit(
                child,
                transform @ pose_matrix(include.findtext("pose")),
                name,
                depth + 1,
            )
        for child in model.findall("model"):
            visit(child, transform, name + "/" + str(child.get("name")), depth + 1)
        for link in model.findall("link"):
            link_transform = transform @ pose_matrix(link.findtext("pose"))
            for collision in link.findall("collision"):
                vertices = geometry_vertices(collision.find("geometry"))
                t = link_transform @ pose_matrix(collision.findtext("pose"))
                world_vertices = vertices @ t[:3, :3].T + t[:3, 3]
                shapes.append(
                    {
                        "name": name
                        + "/"
                        + str(link.get("name"))
                        + "/"
                        + str(collision.get("name")),
                        "vertices": world_vertices.reshape(-1, 3),
                        "triangles": world_vertices,
                    }
                )

    root = ET.parse(world).getroot().find("world")
    if root.findall("include"):
        raise ValueError("World-level include requires explicit support")
    for model in root.findall("model"):
        visit(model, np.eye(4), model.get("name"))
    return shapes, files
