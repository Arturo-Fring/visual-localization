// Экспорт исходной Gazebo COLLADA collision-геометрии через штатный Assimp.
// Вход: DAE-меш. Выход: треугольный binary PLY в системе координат меша.
// Преобразования модели/звена SDF применяются отдельно при построении карты.

#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <cstdint>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: assimp_collision_to_ply INPUT.dae OUTPUT.ply\n";
        return 2;
    }
    std::ifstream source(argv[1], std::ios::binary);
    std::string header(8192, '\0');
    source.read(header.data(), header.size());
    header.resize(static_cast<std::size_t>(source.gcount()));
    if (header.find("<up_axis>Z_UP</up_axis>") == std::string::npos) {
        std::cerr << "Only COLLADA Z_UP meshes are supported\n";
        return 2;
    }
    Assimp::Importer importer;
    const aiScene* scene = importer.ReadFile(
        argv[1], aiProcess_Triangulate | aiProcess_PreTransformVertices |
                     aiProcess_JoinIdenticalVertices | aiProcess_ValidateDataStructure);
    if (!scene || !scene->HasMeshes()) {
        std::cerr << importer.GetErrorString() << '\n';
        return 1;
    }
    std::uint64_t vertex_count = 0;
    std::uint64_t face_count = 0;
    for (unsigned i = 0; i < scene->mNumMeshes; ++i) {
        vertex_count += scene->mMeshes[i]->mNumVertices;
        face_count += scene->mMeshes[i]->mNumFaces;
    }
    std::ofstream out(argv[2], std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\n"
        << "element vertex " << vertex_count << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "element face " << face_count << "\n"
        << "property list uchar int vertex_indices\nend_header\n";
    float min_xyz[3] = {std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::max()};
    float max_xyz[3] = {-min_xyz[0], -min_xyz[1], -min_xyz[2]};
    for (unsigned i = 0; i < scene->mNumMeshes; ++i) {
        const aiMesh* mesh = scene->mMeshes[i];
        for (unsigned j = 0; j < mesh->mNumVertices; ++j) {
            const aiVector3D& v = mesh->mVertices[j];
            // Assimp переводит COLLADA Z_UP в Y_UP; Gazebo использует Z_UP.
            // Обратный поворот: (x, y, z)_Gazebo = (x, -z, y)_Assimp.
            float xyz[3] = {v.x, -v.z, v.y};
            out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            for (int axis = 0; axis < 3; ++axis) {
                min_xyz[axis] = std::min(min_xyz[axis], xyz[axis]);
                max_xyz[axis] = std::max(max_xyz[axis], xyz[axis]);
            }
        }
    }
    std::int32_t offset = 0;
    for (unsigned i = 0; i < scene->mNumMeshes; ++i) {
        const aiMesh* mesh = scene->mMeshes[i];
        for (unsigned j = 0; j < mesh->mNumFaces; ++j) {
            const aiFace& face = mesh->mFaces[j];
            if (face.mNumIndices != 3) {
                std::cerr << "non-triangle face\n";
                return 1;
            }
            const std::uint8_t size = 3;
            out.write(reinterpret_cast<const char*>(&size), 1);
            for (unsigned k = 0; k < 3; ++k) {
                const std::int32_t index = offset + face.mIndices[k];
                out.write(reinterpret_cast<const char*>(&index), sizeof(index));
            }
        }
        offset += mesh->mNumVertices;
    }
    if (!out) {
        std::cerr << "PLY write failed\n";
        return 1;
    }
    std::cout << "vertices=" << vertex_count << " faces=" << face_count
              << " min=" << min_xyz[0] << ',' << min_xyz[1] << ',' << min_xyz[2]
              << " max=" << max_xyz[0] << ',' << max_xyz[1] << ',' << max_xyz[2]
              << '\n';
}
