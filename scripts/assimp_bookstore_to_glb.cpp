// Перенести visual DAE Bookstore в GLB с текстурами для диагностического слоя Rerun.
#include <assimp/Exporter.hpp>
#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <filesystem>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: assimp_bookstore_to_glb INPUT.dae OUTPUT.glb\n";
        return 2;
    }
    const auto source = std::filesystem::absolute(argv[1]);
    const auto target = std::filesystem::absolute(argv[2]);
    std::filesystem::current_path(source.parent_path());
    Assimp::Importer importer;
    const auto *scene = importer.ReadFile(source.filename().string(),
        aiProcess_Triangulate | aiProcess_JoinIdenticalVertices | aiProcess_EmbedTextures);
    if (!scene || !scene->HasMeshes()) {
        std::cerr << importer.GetErrorString() << '\n';
        return 1;
    }
    Assimp::Exporter exporter;
    if (exporter.Export(scene, "glb2", target.string()) != AI_SUCCESS) {
        std::cerr << exporter.GetErrorString() << '\n';
        return 1;
    }
    std::cout << scene->mNumMeshes << " meshes, " << scene->mNumTextures << " embedded textures\n";
}
