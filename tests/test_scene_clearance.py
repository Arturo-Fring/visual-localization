import unittest
import numpy as np
from uirs.research.scene_geometry import (
    pose_matrix,
    projected_obstacle,
    path_is_clear,
    projected_surfaces,
)


class SceneTests(unittest.TestCase):
    def test_nested_rotation_translation(self):
        t = pose_matrix("1 2 0 0 0 1.5707963267948966")
        np.testing.assert_allclose(
            (t @ np.array([1, 0, 0, 1]))[:3], [1, 3, 0], atol=1e-9
        )

    def test_floor_excluded_and_vertical_obstacle_inflated(self):
        self.assertIsNone(
            projected_obstacle(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]]), 0.6)
        )
        obstacle = projected_obstacle(np.array([[0, 0, 0], [1, 0, 1], [0, 1, 1]]), 0.6)
        self.assertFalse(path_is_clear([[-1, 0.2], [2, 0.2]], [obstacle]))
        self.assertTrue(path_is_clear([[-1, 2], [2, 2]], [obstacle]))

    def test_separate_walls_do_not_fill_room_interior(self):
        triangles = np.array(
            [[[0, 0, 0], [0, 2, 0], [0, 0, 2]], [[3, 0, 0], [3, 2, 0], [3, 0, 2]]]
        )
        obstacle = projected_surfaces(triangles, 0.4)
        self.assertTrue(path_is_clear([[1, 1], [2, 1]], [obstacle]))
        self.assertFalse(path_is_clear([[-1, 0.5], [1, 0.5]], [obstacle]))




class ColladaSourceTests(unittest.TestCase):
    def test_mesh_scene_transform_units_and_sdf_scale(self):
        import tempfile
        from pathlib import Path
        import collada
        from uirs.research.scene_geometry import collision_shapes

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "object"
            model.mkdir()
            mesh = collada.Collada()
            mesh.assetInfo.upaxis = "Z_UP"
            mesh.assetInfo.unitmeter = 0.01
            mesh.assetInfo.unitname = "centimeter"
            source = collada.source.FloatSource(
                "vertices", np.array([0, 0, 0, 100, 0, 0, 0, 100, 100]), ("X", "Y", "Z")
            )
            geometry = collada.geometry.Geometry(mesh, "geometry", "triangle", [source])
            inputs = collada.source.InputList()
            inputs.addInput(0, "VERTEX", "#vertices")
            geometry.primitives.append(
                geometry.createTriangleSet(np.array([0, 1, 2]), inputs, None)
            )
            mesh.geometries.append(geometry)
            node = collada.scene.Node(
                "node",
                children=[collada.scene.GeometryNode(geometry, [])],
                transforms=[collada.scene.TranslateTransform(100, 0, 0)],
            )
            scene = collada.scene.Scene("scene", [node])
            mesh.scenes.append(scene)
            mesh.scene = scene
            with (model / "mesh.dae").open("wb") as stream:
                mesh.write(stream)
            world = root / "world.sdf"
            world.write_text(
                """<sdf version="1.6"><world name="test"><model name="object"><pose>1 2 0 0 0 0</pose><link name="link"><pose>0 0 1 0 0 0</pose><collision name="c"><pose>0 0 .5 0 0 0</pose><geometry><mesh><uri>model://object/mesh.dae</uri><scale>2 3 1</scale></mesh></geometry></collision></link></model></world></sdf>"""
            )
            shapes, files = collision_shapes(world, root)
            np.testing.assert_allclose(
                shapes[0]["triangles"][0], [[3, 2, 1.5], [5, 2, 1.5], [3, 5, 2.5]]
            )
            self.assertIn((model / "mesh.dae").resolve(), files)

if __name__ == "__main__":
    unittest.main()
