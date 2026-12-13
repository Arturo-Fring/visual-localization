// Порядок равных ключей Morton зависит от реализации std::sort.
// Используем ту же сортировку libstdc++, что и в PTexLib.cpp из ReplicaSDK.
#include <algorithm>
#include <cstdint>
#include <vector>
extern "C" void order_faces(uint32_t* key, uint32_t* order, int n) {
    std::vector<uint32_t> ids(n);
    for (int i=0; i<n; ++i) ids[i]=i;
    std::sort(ids.begin(),ids.end(),[key](uint32_t a,uint32_t b){return key[a]<key[b];});
    std::copy(ids.begin(),ids.end(),order);
}
