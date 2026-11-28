# Литература УИРС — рабочий указатель (28.11.2026)
Список для пополнения. Ссылки не означают, что статьи полностью прочитаны или методы проверены. Официальный фокус текущего семестра: топологическая локализация и графовый поиск пути; 3D и метрическая поза — исследовательские расширения.

## Приоритет: карта, съёмка и отбор эталонов
- Keyframe Selection for Visual Localization and Mapping Tasks: A Systematic Literature Review (2023) — https://doi.org/10.3390/robotics12030088
- Kornilova et al., Dominating Set Database Selection for Visual Place Recognition (2023) — https://arxiv.org/abs/2303.05123 ; https://prime-slam.github.io/place-recognition-db/ — граф перекрытия и компактная база.
- Visual Localization in 3D Maps: Comparing Point Cloud, Mesh, and NeRF Representations (2026) — https://doi.org/10.1007/s10514-025-10232-5 — выбор поз камер и синтетические RGB-D эталоны.
- ActLoc: Learning to Localize on the Move via Active Viewpoint Selection (2025) — https://proceedings.mlr.press/v305/li25b.html — информативные направления наблюдения.
- Where Is Your Place, Visual Place Recognition? (2021) — https://ijcai.org/proceedings/2021/603 — пространственное перекрытие и определение места.
- Coverage Optimization for Camera View Selection — https://arxiv.org/abs/2604.05259 — кандидат для дальнейшей проверки применимости.

## Реконструкция и позы
- Schönberger, Frahm, Structure-from-Motion Revisited (2016) — https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html
- COLMAP — https://colmap.github.io/tutorial/ ; https://colmap.github.io/format.html
- MASt3R — https://github.com/naver/mast3r
- MASt3R-SfM (2024) — https://arxiv.org/abs/2409.19152
- MapAnything (2025) — https://arxiv.org/abs/2509.13414 ; https://github.com/facebookresearch/map-anything — предсказание метрической геометрии; масштаб проверять отдельно.

## Локализация и компактность
- Sarlin et al., From Coarse to Fine (2019) — https://openaccess.thecvf.com/content_CVPR_2019/html/Sarlin_From_Coarse_to_Fine_Robust_Hierarchical_Localization_at_Large_Scale_CVPR_2019_paper.html ; https://github.com/cvg/Hierarchical-Localization
- AnyLoc — https://arxiv.org/abs/2308.00688 — агрегация признаков DINOv2.
- A Guide to Structureless Visual Localization (2026) — https://doi.org/10.1007/s11263-026-02780-9
- SceneSqueezer (2022) — https://openaccess.thecvf.com/content/CVPR2022/html/Yang_SceneSqueezer_Learning_To_Compress_Scene_for_Camera_Relocalization_CVPR_2022_paper.html — отбор 3D-точек и квантование дескрипторов.
- Simple but Effective Triplet-Based Compression Strategies for Compact Visual Localization (2026) — https://openaccess.thecvf.com/content/CVPR2026/papers/Sattler_Simple_but_Effective_Triplet-Based_Compression_Strategies_for_Compact_Visual_Localization_CVPR_2026_paper.pdf
- ORB-SLAM3 (2021) — https://doi.org/10.1109/TRO.2021.3075644 — базовая система для сравнения при готовой карте.
- VPR-Bench — https://doi.org/10.1007/s11263-021-01469-5
- OpenLORIS-Scene — https://lifelong-robotic-vision.github.io/dataset/scene.html — изменения среды.
- DynaSLAM (2018) — https://ieeexplore.ieee.org/abstract/document/8421015

## Цифровой двойник — необязательно в текущем семестре
- Open3D Surface Reconstruction — https://www.open3d.org/docs/latest/tutorial/geometry/surface_reconstruction.html — Poisson и Ball Pivoting.
- SuGaR (2024) — https://anttwo.github.io/sugar/ — извлечение mesh из поверхностно-ориентированных гауссиан.

При чтении фиксировать: задача, исходные данные, метод, метрики, ограничения, применимость к UIRS. Отдельно отмечать, что проверено экспериментально.
