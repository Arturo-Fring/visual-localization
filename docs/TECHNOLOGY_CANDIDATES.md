# Открытый реестр технологий и методов УИРС (A–P)

Дата переноса: 2026-11-29. Источник: расширенный исследовательский обзор из обсуждения УИРС. Это **не окончательный стек**, не рейтинг и не перечень обязательных к реализации технологий. Сохраняются в том числе альтернативные архитектуры, классические контрольные методы и предварительно найденные работы 2025–2026 годов.

**Статус по умолчанию: кандидат, требует индивидуальной проверки.** Годы ниже ориентировочные (препринт или публикация); названия, ссылки, доступность кода/весов, лицензии, результаты, требования к RAM/VRAM и применимость проверять по первоисточникам. При переносе новые поиски и эксперименты не проводились. Некоторые названия являются семействами методов или поисковыми формулировками, а не отдельными готовыми программными пакетами. Повторения между разделами намеренны.

Официальное задание: [UIRS_ASSIGNMENT.md](UIRS_ASSIGNMENT.md). Основная библиография: [LITERATURE.md](LITERATURE.md). Планирование съёмки: [LITERATURE_VIEW_PLANNING_CHEATSHEET.md](LITERATURE_VIEW_PLANNING_CHEATSHEET.md).

Углублённый анализ от 2026-12-03: [новые исследовательские эксперименты](RESEARCH_BREADTH_2026-12-03.md).
В нём сопоставлены фактические пилоты и альтернативные механизмы, проверены
первоисточники выбранных кандидатов и выделены CPU/GPU/перспективные задания.
Этот анализ не меняет статус остальных записей реестра на «проверено».

## A. Восстановление поз камер и геометрии

### A1. Классические и гибридные SfM
- COLMAP (2016+), OpenMVG, OpenSfM, AliceVision / Meshroom, TheiaSfM, GLOMAP (2024), GTSfM, PixSfM (2021), VGGSfM (2024), MASt3R-SfM (2024–2025).
- GLUEMAP (2026), Hierarchical SfM + VGGT-Ω (2026): кандидаты на гибрид глобального SfM и feed-forward реконструкции.

### A2. Нейросетевые геометрические реконструкторы
- DUSt3R (2024): карты пространственных точек по парам.
- MASt3R (2024): плотные соответствия и геометрия.
- Spann3R (2024–2025): пространственная память.
- CUT3R, Fast3R, MV-DUSt3R+, MUSt3R, VGGT, Pow3R, π³ / Pi3 (2025): последовательная или многовидовая реконструкция, геометрические априорные данные, позы, глубина.
- MapAnything, Depth Anything 3 (2025–2026): многовидовая геометрия, возможность метрического предсказания (проверять масштаб).
- G-CUT3R, Pi3-X, OmniVGGT, VGGT-Ω, PanoVGGT, SAIL-Recon, MERG3R, Scal3R (2026): расширение входов, масштабирование, панорамы, память и локализация.

### A3. Длинные последовательности и большие помещения
- VGGT-Long, SwiftVGGT, StreamVGGT (2025–2026).
- VGG-T³, TALO, LingBot-Map, LoGeR, Mem3R, G-MASt3R-SfM, Glob3R, PAS3R, Online3R, HorizonStream, S-MUSt3R (2026): окна, память, глобальное согласование, графовый отбор ракурсов и потоковая обработка.

Источники и точки входа:
- https://colmap.github.io/
- https://github.com/colmap/glomap
- https://github.com/facebookresearch/vggsfm
- https://arxiv.org/abs/2409.19152
- https://borglab.github.io/gtsfm/
- https://github.com/facebookresearch/map-anything
- https://github.com/minoTrey/DUSt3R-Paper-Collection
- https://richardchen225.github.io/vggt_survey/
- https://www.sciencedirect.com/science/article/pii/S2096579626000203
- https://link.springer.com/article/10.1007/s41064-026-00412-y

Сравнивать: долю зарегистрированных камер, ошибки поз после SE(3)/Sim(3)-согласования, ошибку масштаба отдельно, геометрию, устойчивость к разреженным ракурсам, время и память.

## B. Глубина и монокулярная/многовидовая геометрия

- MiDaS, DPT, ZoeDepth, Metric3D, Metric3D V2, Depth Anything V1, Depth Anything V2, Depth Pro, Marigold, UniDepth (2019–2024).
- UniDepth V2, UniK3D, MoGe, MoGe-2, Prompt Depth Anything, Video Depth Anything (2025).
- Depth Anything 3, MapAnything (2025–2026).
- Проверять, относительная ли глубина, метрическая ли, предсказываются ли нормали/внутренние параметры и согласованы ли карты между кадрами.
- Кандидат для аппаратного сравнения: Which Depth Estimator for Jetson AGX Orin? (2026), https://arxiv.org/abs/2610.27199

## C. Представления 3D-сцен

### C1. Геометрические
- Sparse Point Cloud, Dense Point Cloud, Surfel Map, Occupancy Grid, OctoMap, TSDF, ESDF, Mesh.
- Poisson Surface Reconstruction, Ball Pivoting, Marching Cubes, Texture Mapping.
- Сравнивать пригодность для видимости, свободного пространства, планирования ракурсов, локализации и физического симулятора.

### C2. NeRF / Gaussian Splatting
- NeRF, Instant-NGP, Nerfacto, 3D Gaussian Splatting.
- Mip-Splatting, 2D Gaussian Splatting, Gaussian Opacity Fields, SuGaR, GS2Mesh, Scaffold-GS, LangSplat (2024).
- https://anttwo.github.io/sugar/
- https://www.open3d.org/docs/latest/tutorial/geometry/surface_reconstruction.html

### C3. Feed-forward Gaussian Splatting
- pixelSplat, MVSplat, FreeSplat, Splatt3R (2024–2025).
- NoPoSplat, DepthSplat, AnySplat, FLARE, SPFSplat, RegGS (2025).
- SaLon3R, ProSplat, GlobalSplat, GrapeSplat, DeltaSplat (2026).
- GlobalSplat: компактные глобальные токены сцены, https://github.com/R-Itk/globalsplat

Вопрос: нужна ли вообще фотореалистичная сцена для локализации, или она полезна только офлайн для выбора наблюдений и генерации ракурсов?

## D. Планирование съёмки / Next Best View

### D1. Классические постановки
- Uniform Grid Sampling, Poisson Disk Sampling, Farthest Point Sampling.
- Frontier Exploration, Boustrophedon Coverage, Medial Axis / Skeletonization, Visibility Graph.
- Art Gallery Problem, Watchman Route Problem, Informative Path Planning, Orienteering Problem.
- Fisher Information, Expected Information Gain.

### D2. Активная реконструкция и выбор камер
- ActiveNeRF, ActiveRMAP (2022); FisherRF, GS-Planner (2024).
- ActiveGS, ActiveSplat, ActiveGAMER, ActiveInitSplat, NextBestPath, GLEAM, POp-GS, GauSS-MI, Next Best Sense (2025).
- Hestia, COVER, PlanGS, ActivePolicy, Active3D, OUGS, SA-ResGS, STAR-GS, AGILE-GS (2026).
- ActLoc (2025): выбор направления для локализации, а не просто реконструкции.

Источники:
- https://chengine.github.io/nbv_gym/
- https://www.sciencedirect.com/science/article/pii/S2667393225000171
- https://proceedings.mlr.press/v305/li25b.html
- https://www.sciencedirect.com/science/article/pii/S095070512601717X
- https://github.com/zjwzcx/awesome-spatial-exploration-policy
- https://arxiv.org/abs/2604.05259

Раздельно оценивать геометрическое покрытие и качество локализации. Оптимальный для реконструкции ракурс может быть неоптимальным для робота. Сравнить проходы, зигзаг, периметр, равномерную и адаптивную съёмку при одинаковом бюджете кадров/маршрута.

## E. Keyframes, Keyviews и достаточность карты

- Temporal Sampling, Distance-based Selection, Rotation-based Selection, Feature-based Selection.
- Overlap-based Selection, Covisibility-based Selection.
- Dominating Set, Connected Dominating Set, Set Cover, Maximum Coverage, Weighted Set Cover, Facility Location, Submodular Optimization.
- K-means, K-medoids, DBSCAN, HDBSCAN, Determinantal Point Processes.
- Information Gain, Pose Uncertainty Selection, Intelligent Reference Curation.
- GPVK-VL (2025), LEGS (2026): виртуальные эталоны из геометрии/гауссиан.
- COVER, G-MASt3R-SfM (2026).

Источники:
- https://prime-slam.github.io/place-recognition-db/
- https://arxiv.org/abs/2303.05123
- https://doi.org/10.3390/robotics12030088
- https://openaccess.thecvf.com/content/CVPR2025/html/Li_GPVK-VL_Geometry-Preserving_Virtual_Keyframes_for_Visual_Localization_under_Large_Viewpoint_CVPR_2025_paper.html
- https://www.mdpi.com/2313-433X/12/2/84

Различать keyframe (существующий кадр), keyview (поза наблюдения, возможно ещё не снятая) и node (топологическое место). Не удалять физически разные места только по сходству изображения. Проверять пропуск, добавление и смещение эталонных поз, число эталонов, покрытие, различимость и качество на независимых проходах.

## F. Visual Place Recognition (VPR)

### F1. Классические и специализированные
- FAB-MAP, DBoW2, SeqSLAM, NetVLAD, GeM, AP-GeM, Patch-NetVLAD, TransVPR, CosPlace, EigenPlaces, MixVPR, AnyLoc, SALAD, CricaVPR, BoQ, SelaVPR, EffoVPR, Pair-VPR (2008–2025).

### F2. Кандидаты 2025–2026
- MegaLoc, SelaVPR++, SuperPlace, UniPR-3D.
- EfficientVPR, HAM-VPR, MscaVPR, A2GC, HypeVPR, DialogueVPR (2026).

### F3. Универсальные экстракторы
- ResNet, MobileNetV3, EfficientNet, EfficientViT, DINO, DINOv2, DINOv3 (2025), CLIP, SigLIP / SigLIP 2, VGGT, MASt3R.

Источники:
- https://anyloc.github.io/
- https://github.com/facebookresearch/dinov3
- https://arxiv.org/abs/2512.21078
- https://arxiv.org/abs/2603.13917 (сравнение VPR для retrieval в 3D vision и robotics)
- https://doi.org/10.1007/s11263-021-01469-5 (VPR-Bench)

Различать backbone, агрегацию и reranking. Сравнивать на внутренних сценах, при одинаковом бюджете базы, без повторных кадров в тесте.

## G. Локальные признаки и matching

### G1. Детекторы/дескрипторы
- SIFT, SURF, ORB, BRISK, AKAZE, HardNet, SuperPoint, D2-Net, R2D2, DISK, ALIKE, ALIKED, DeDoDe, XFeat, SOLD2 (линейные ориентиры).

### G2. Сопоставление
- BFMatcher, FLANN, SuperGlue, LightGlue, LoFTR, ASpanFormer, DKM, RoMa, EfficientLoFTR, MASt3R, XoFTR.
- MINIMA, MatchAnything, JamMa, L2M, CasP (2025).
- RoMa v2 (2025–2026), LoMa, TextFM, RoMa-Ω (2026).
- https://github.com/davnords/LoMa
- https://github.com/vignywang/Awesome-Local-Feature-Matching

Сравнивать число/распределение геометрически корректных соответствий, ошибки относительной/абсолютной позы, задержку и память. Не сравнивать детектор и matcher как взаимозаменяемые блоки.

## H. Метрическая локализация

### H1. Геометрические решатели
- P3P, EPnP, SQPnP, UPnP, RANSAC, LO-RANSAC, MAGSAC++, Bundle Adjustment, PoseLib.
- Absolute Pose Estimation, Relative Pose Estimation, Pose Triangulation, Semi-Generalized Relative Pose.

### H2. Локализационные системы и регрессия координат
- Active Search, PoseNet, DSAC / DSAC++, hloc, InLoc, PixLoc, LoFTR-based Localization, ACE, GLACE, ACE Zero, SACReg.
- Reloc3r, R-SCoRe, Scene Coordinate Reconstruction Priors (2025).
- ImLoc, ON3R, CoLoR, SG2Loc, Absolute + Semi-Generalized Relative Poses (2026).

### H3. Локализация по пространственным представлениям
- iNeRF, NeRF-based Localization, Render-and-Compare.
- SplatLoc, GSVisLoc, GPVK-VL (2025).
- LEGS, PGCR, Visual Localization in 3D Maps (2026).

Источники:
- https://github.com/cvg/Hierarchical-Localization
- https://nianticlabs.github.io/ace/
- https://openaccess.thecvf.com/content/CVPR2025/html/Dong_Reloc3r_Large-Scale_Training_of_Relative_Camera_Pose_Regression_for_Generalizable_CVPR_2025_paper.html
- https://ludvigdillen.github.io/ON3R/
- https://arxiv.org/abs/2601.04185
- https://openaccess.thecvf.com/content/CVPR2026/html/Mao_CoLoR_The_Devil_is_in_Scene_Coordinate_Regression_for_Large-Scale_CVPR_2026_paper.html
- https://doi.org/10.1007/s11263-026-02780-9
- https://doi.org/10.1007/s10514-025-10232-5

Семейства архитектур: A — image retrieval / дескрипторы и узлы; B — разреженные 3D-ориентиры + PnP; C — RGB-D/point maps в привязке к keyviews + PnP; D — полная сцена и синтез/сопоставление ракурсов. Дополнительные альтернативы: structureless, регрессия координат, scene graph, многовидовые и гибридные методы. Метрическая локализация — расширение, не обязательный результат 7-го семестра.

## I. Сжатие и представление карты

### I1. Методы
- Global Descriptor Matrix, Mean Pooling, Max Pooling, GeM Pooling, Multi-prototype Representation.
- Bag of Visual Words, VLAD, Fisher Vector, PCA, Binary Hashing, Scalar Quantization, Product Quantization, Residual Quantization, FP16 / INT8.
- Landmark Pruning, Covisibility Compression, Implicit Neural Map, Latent Scene Tokens.

### I2. Исследовательские разработки
- Hybrid Scene Compression (2018), SceneSqueezer (2022), NeuMap, ACE, Dominating Set Database Selection (2023).
- GLACE, Scaffold-GS, LightGaussian, Compact 3D Gaussian Representation, HAC (2024).
- GlobalSplat, CompactSplat, CoLoR, Triplet-Based Compression, EfficientVPR (2026).

Источники:
- https://openaccess.thecvf.com/content/CVPR2022/html/Yang_SceneSqueezer_Learning_To_Compress_Scene_for_Camera_Relocalization_CVPR_2022_paper.html
- https://nianticlabs.github.io/ace/
- https://openaccess.thecvf.com/content/CVPR2026/papers/Sattler_Simple_but_Effective_Triplet-Based_Compression_Strategies_for_Compact_Visual_Localization_CVPR_2026_paper.pdf
- https://github.com/R-Itk/globalsplat

Сравнить image-based, descriptor-based, prototype-based, landmark-based, depth-based, graph-based, object-based, implicit neural, Gaussian-based и hybrid map. Размер карты считать отдельно от общих весов модели; проверять точность при равном бюджете хранения.

## J. Графы и топологические карты

### J1. Структуры и алгоритмы
- View Graph, Covisibility Graph, Pose Graph, Factor Graph, Topological Graph, Visibility Graph, Scene Graph, Hierarchical Scene Graph, Voronoi Graph, Probabilistic Roadmap.
- Dijkstra, A*, D* Lite, Graph Neural Networks, Graph Attention Networks.

### J2. Системы
- RatSLAM, FAB-MAP, RTAB-Map, Neural Topological SLAM, Hydra, ConceptGraphs, HOV-SG, Open3DSG, Clio, Khronos.
- FunGraph (2025), FOUND-IT, SG2Loc (2026).
- SG2Loc: https://proceedings.mlr.press/v306/damblon26a.html

Физическая проходимость, визуальное сходство, совместная видимость и относительные позы — разные типы рёбер. Навигационный граф обязателен по заданию. Остальные графы исследовать по назначению, не вводить без необходимости.

## K. Динамика и долговременное обновление

### K1. Динамические объекты
- RANSAC, Optical Flow, RAFT, CoTracker, TAPIR, Mask R-CNN, SAM, SAM 2.
- DynaSLAM, DS-SLAM, RDS-SLAM.
- STSLAM, DHP-SLAM (2025); DynaGSLAM, GD-SLAM, MSF-SLAM (2026).

### K2. Изменение карты
- Multi-session Mapping, Experience-based Mapping, Intelligent Reference Curation, Change Detection, Landmark Persistence, Temporal Decay, Continual Learning, Map Forgetting, Khronos.
- Gaussian Mapping for Evolving Scenes, Predictive and Adaptive Maps, Lifelong Mapping with Multi-view Projection (2026).

Источники:
- https://ieeexplore.ieee.org/abstract/document/8421015
- https://lifelong-robotic-vision.github.io/dataset/scene.html
- https://openaccess.thecvf.com/content/CVPR2026/html/Yugay_Gaussian_Mapping_for_Evolving_Scenes_CVPR_2026_paper.html
- https://arxiv.org/abs/2603.12460
- https://www.mdpi.com/1424-8220/26/19/6242

Раздельно проверять временные перекрытия, перестановку мебели, свет и долговременные изменения. Не обновлять карту по неподтверждённой позе.

## L. Неоднозначность, последовательность, активная локализация

- Top-K Retrieval, Geometric Verification, Similarity Margin, Entropy-based Confidence, Open-set Recognition.
- HMM, Viterbi Algorithm, SeqSLAM, Dynamic Time Warping, Bayesian Filtering, Monte Carlo Localization, Multi-Hypothesis Tracking.
- POMDP, Active Localization, ActLoc (2025), UniPR-3D (2025–2026), SG2Loc, DialogueVPR (2026).
- https://proceedings.mlr.press/v305/li25b.html
- https://arxiv.org/abs/2512.21078
- https://proceedings.mlr.press/v306/damblon26a.html

Сохранять конкурирующие гипотезы, поддерживать отказ/unknown, оценивать ложные уверенные ответы и покрытие. Если наблюдения неразличимы, нужны последовательность, дополнительный ракурс или иной сенсор.

## M. SLAM и визуальная одометрия

### M1. Классические
- PTAM, LSD-SLAM, ORB-SLAM, ORB-SLAM2, ORB-SLAM3, RTAB-Map, DSO, SVO / SVO2, VINS-Mono, OpenVINS.

### M2. Нейросетевые
- DROID-SLAM, DPVO, DPV-SLAM, NICE-SLAM, Co-SLAM, GO-SLAM, ESLAM.
- MASt3R-SLAM, SLAM3R, VGGT-SLAM, EC3R-SLAM (2025).
- MASt3R-Fusion, ACE-SLAM (2025–2026).
- ViSTA-SLAM, VGGT-SLAM++, VGGT-SLAM 2.0, AIM-SLAM, ScaRF-SLAM (2026).

### M3. Gaussian SLAM
- Gaussian Splatting SLAM / MonoGS, SplaTAM, GS-SLAM, Photo-SLAM, Gaussian-SLAM, DROID-Splat, Splat-SLAM (2024–2025).
- S3PO-GS, ActiveGS (2025), DynaGSLAM, GD-SLAM, STAR-GS (2026).

Источники:
- https://doi.org/10.1109/TRO.2021.3075644
- https://github.com/rmurai0610/MASt3R-SLAM
- https://github.com/MIT-SPARK/VGGT-SLAM
- https://www.roboticsproceedings.org/rss22/p051.html
- https://github.com/3D-Vision-World/All-3R-SLAM-in-this-Repo
- https://github.com/3D-Vision-World/awesome-NeRF-and-3DGS-SLAM

Сравнивать одинаковые сенсорные условия и режимы: создание карты, повторная локализация в готовой карте, потеря позы, изменения, вычислительные ресурсы. Visual odometry не тождественна SLAM. Не давать своему методу GT или готовую карту при сравнении с SLAM без аналогичной информации.

## N. Симуляция, цифровые двойники, Real2Sim

### N1. Инструменты
- Gazebo Classic, Gazebo Sim, Webots, CoppeliaSim, NVIDIA Isaac Sim, Isaac Lab, Habitat-Sim, iGibson, AI2-THOR, SAPIEN, MuJoCo, BlenderProc.
- Open3D, MeshLab, Blender, Nerfstudio, gsplat.

Статус готовых Gazebo Classic сцен на 2026-12-10: AWS Bookstore, Hospital
и Small Warehouse **загружены, проверены Gazebo 11 и экспериментально сняты
свободной RGB-D камерой**; Clearpath Office и 3DGEMS Office Small загружены и
проходят статическую проверку, но динамический spawn камеры дал таймаут.
Физическая проходимость youBot ещё не проверена ни в одном новом мире.
Миры 3DGEMS Office Large, Workshop и `robot_worlds` Office имеют обнаруженные
неполные ресурсы или ошибку XML. Подробные источники, лицензии и ограничения:
[каталог сцен](SCENE_CATALOG.md). Это не статус моделей локализации.

Авторская реализация [PlaceRecognitionDB](https://github.com/prime-slam/place-recognition-db)
для отбора Dominating Set **скачана и изучена**; её полный pipeline не
устанавливался. Математический шаг по воксельному IoU и NetworkX
**экспериментально проверен** на 16 новых reference-кадрах Bookstore:
[отчёт и ограничения](DOMINATING_SET_BOOKSTORE_2026-12-10.md).

### N2. Современные Real2Sim
- SplatSim, RoboGSim (2024–2025).
- Real2Render2Real, RoboSimGS, GaussGym (2025–2026).
- GSWorld, GaussTwin, Real-to-Sim Policy Evaluation (2026).
- https://robogsim.github.io/

Исследовать раздельные visual/collision модели, textured mesh и внешний Gaussian-рендерер. Не путать реалистичный рендеринг с физически достоверной геометрией. Реальная аудитория и её цифровой двойник — расширение; существующий мир Gazebo пригоден как независимая контролируемая сцена.

## O. Вычислительная эффективность

- ONNX Runtime, OpenVINO, TensorRT, torch.compile, FP16 / BF16, INT8 Quantization, Knowledge Distillation, Model Pruning.
- FAISS, HNSW, IVF-PQ, XFeat, JamMa, EfficientVPR.
- Keyframe-only Inference, Adaptive Resolution, Hierarchical Retrieval, Edge Computing, Edge-Cloud Offloading.
- Платформы для сравнения: штатный компьютер конкретного youBot (проверить фактическую конфигурацию), x86 mini-PC, Jetson Orin Nano / NX / AGX Orin, внешний GPU-компьютер.

Измерять отдельно офлайн-построение карты и онлайн-локализацию, размер карты/весов, RAM, VRAM, CPU, задержки, частоту, сетевую передачу. Не заявлять минимальные аппаратные требования до измерений.

## P. Датасеты и стенды

- COLD Freiburg, OpenLORIS-Scene, 7-Scenes, 12-Scenes, TUM RGB-D, ICL-NUIM, EuRoC MAV, TartanAir.
- Replica, ScanNet, ScanNet++, Matterport3D, HM3D, Gibson, Hypersim, LaMAR.
- Baidu Mall, InLoc Dataset, Mapillary Street-Level Sequences, Aachen Day-Night.
- MegaDepth, DL3DV-10K, ETH3D, Tanks and Temples, E3D-Bench, HardMatch.
- Собственный Gazebo Dataset (AWS RoboMaker Small House), собственные фотографии аудиторий ТПУ.
- https://lifelong-robotic-vision.github.io/dataset/scene.html
- https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/

Выбирать по задаче, наличию истинных поз/глубины, внутренней среде, размеру, доступности и лицензии. Не скачивать всё сразу.

## Особо интересные работы для первичного чтения (не рейтинг)

SG2Loc, ImLoc, ON3R, COVER, GPVK-VL, UniPR-3D, GlobalSplat, CoLoR, VGGT-SLAM 2.0, Gaussian Mapping for Evolving Scenes. Ссылки в соответствующих разделах. Вместе с Dominating Set, ActLoc и обзором Structureless Visual Localization они затрагивают основные альтернативные архитектуры и вопросы карты.

## Карточка кандидата

Для каждого углублённо изученного кандидата фиксировать:
- ID, название, раздел A–P, статья (DOI/arXiv), дата первой версии и публикации, официальный код.
- Задача, входы/выходы, необходимые параметры камеры/масштаб/сенсоры, представление сцены.
- Обучение на собственной сцене или готовые веса, лицензия и доступность.
- Результаты автора и независимые проверки (метрики, датасет, условия).
- Ограничения, CPU/GPU/RAM/VRAM, размер модели и карты, время обработки.
- Применимость к исследовательским вопросам, предлагаемый контрольный эксперимент.
- Статус: найден → проверен по первоисточнику → изучен → протестирован → выбран/отклонён с причинами.
- Отдельно отмечать неизвестные параметры, не заполнять их догадками.

Реестр пополняется в ходе исследования. Срок сдачи 7-го семестра не является основанием объявлять исследовательский поиск завершённым. Выбор окончательной архитектуры и методов должен опираться на литературу и результаты.

## Дополнение от 4 декабря 2026 года

[Геометрия, карта и выбор поз камеры](RESEARCH_GEOMETRY_MAPPING_VIEW_PLANNING.md) разбирает, какие выходы перечисленных методов можно использовать независимо и чем проверять их пользу для youBot.

- **MoGe-3** добавляет объёмное уточнение монокулярной геометрии. Контроль — MoGe-2 Small с нормалями на одинаковых RGB и K.
- **Pi3X** выделен отдельно от Pi3 для абляции калибровки, частичной глубины и одометрии.
- **VGGT-Ω** позволяет проверить обмен межкадровой информацией через регистры. **CUT3R** даёт другой механизм — обновляемое состояние сцены.
- **Полный MASt3R-SfM** с retrieval и sparse global alignment следует учитывать как отдельного кандидата относительно уже использованного MASt3R с выравниванием DUSt3R.
- **Карты направлений наблюдения, видимости и поддержки поверхности** можно испытывать независимо от семейства реконструктора. Для следующей позы сравниваются геометрический прирост, информация о позе и прирост различимости мест.

### Проверяемые статусы практического освоения

| Компонент | Статус на 2026-12-04 | Фактический результат и граница |
|---|---|---|
| Open3D: RGB-D cloud, TSDF, mesh | Экспериментально исследован на CPU | 8 кадров Small House с oracle-позами; [числа и пример](SPATIAL_REPRESENTATIONS_2026-12-04.md) |
| Occupancy 3D | Экспериментально исследован на CPU | Свободные/занятые ячейки из тех же RGB-D; это не подтверждение проходимости |
| Surfel-диски | Экспериментально исследованы на CPU | [6383 диска; три радиуса и 24 query](SURFEL_MAP_2026-12-06.md); риск ложной окклюзии при большом радиусе |
| Локальные подкарты | Реализована и синтетически проверена группировка RGB-D | `uirs/maps/local_submaps.py`; сравнение границ, перекрытия и слияния ещё не проведено |
| Uniform, дискретный Poisson, NBV и Fisher proxy | Экспериментально исследованы в hidden replay | Бюджет 8 из 32; [покрытие и длина маршрута](VIEW_PLANNING_REPLAY_2026-12-04.md). Позиции кандидатов oracle |
| Occupancy-фронтир и прирост следующего вида | Экспериментально исследованы на CPU | [Одношаговый hidden-depth опыт](NEXT_VIEW_PROXY_GAIN_2026-12-06.md): NBV/Fisher по известным точкам отрицательно связаны с новым покрытием, фронтир слабый; критерии решают разные задачи |
| MoGe-2 ViT-S Normal ONNX | Установлен, функционально проверен и экспериментально исследован на CPU | 8 raw pointmap/normal/mask; [контракт и метрики](MOGE2_ONNX_CPU_2026-12-04.md). Метрический postprocessing не выполнен |
| Depth Anything 3 Small | Установлен, CPU-inference двух видов проверен | Неметрические depth/confidence/камеры: [результат](DA3_SMALL_CPU_2026-12-06.md); сравнительный эксперимент впереди |
| Depth Anything 3 Base | Проверен по официальному исходнику | Локальной установки и inference нет |
| VGGT | Веса проверены, CUDA-окружение и импорт проверены | 5,0 ГБ, SHA256 и центральная ссылка проверены; inference на GPU не выполнен |
| Pi3/Pi3X | Веса проверены, CUDA-окружение и импорт проверены | Примеры с предварительной проверкой RAM/VRAM; inference на GPU не выполнен |
| BoQ ResNet50 | Установлен, CPU-inference проверен | Дескрипторы восьми видов; импортируемый адаптер и пример одного RGB |
| MixVPR ResNet50 512D | Установлен, CPU-inference восьми видов проверен | [Дескрипторы и пространственные признаки](MIXVPR_CPU_2026-12-06.md); независимое VPR-сравнение ещё не проведено |
| R2D2 WASF N16 | Установлен, CPU-инференс и геометрическая проверка двух пар | [Точки, плотные confidence и F-инлайеры](R2D2_CPU_2026-12-07.md); лицензия CC BY-NC-SA 3.0 |
| LIMAP 2.0 core | Установлен и практически изучен на четырёх Small House и пяти Loop House RGB-D видах | [Подъём 2D-линий в локальную 3D-систему](LIMAP_RGBD_LINES_2026-12-07.md); полная SfM-цепочка и линия→поза не запускались |
| MUSIQ SPAQ TensorFlow2 | Установлен, CPU-inference четырёх видов проверен | [Score и расход RAM](MUSIQ_SPAQ_CPU_2026-12-06.md); оригинальный JAX NPZ отдельно не запускался |
| MANIQA Koniq10k | Установлена в отдельном CPU-окружении, inference и пилотная оценка 32 видов | [Score, ViT-токены и сопоставление с VPR](MANIQA_CPU_2026-12-07.md); качество слабо связано с вкладом эталона в этом наборе |
| SelaVPR MSLS | Веса проверены, CUDA-окружение и импорт проверены | Глобальный и плотный локальный выходы предусмотрены адаптером; inference на GPU не выполнен |
| MoGe-3, CUT3R, StreamVGGT, AnyLoc, CricaVPR | Кандидаты, часть литературно изучена | Практический результат в текущем цикле не заявлен |

Лицензии конкретных весов и применимость результатов к независимой
локализации проверять отдельно. Указанные статусы не являются выбором
окончательного стека.

### Практическое дополнение: новые веса

Состояние загрузок и воспроизводимые команды зафиксированы в
`NEW_MODEL_ACQUISITION_2026-12-04.md`. Скачанные веса DA3 Small,
UniDepth V2 Small, Metric3D V2 Small ONNX, MUSIQ SPAQ и BoQ ResNet50
зарегистрированы в локальном реестре SHA256. Metric3D ONNX прошёл
однокадровый CPU-forward с выходами depth, normal и confidence;
корректность preprocessing и метрической глубины ещё не проверена.
BoQ ResNet50 проверен на восьми CPU-кадрах: дескрипторы 16384 и
матрица сходства без оценки независимой локализации.
Pi3, Pi3X и VGGT скачаны и проверены по SHA256. SelaVPR скачан
из авторского Google Drive. Статус «скачан» не
означает «установлен» либо «экспериментально исследован».

После этой записи UniDepth V2 Small отдельно получил статус
**CPU-inference проверен**: один кадр, сохранены depth, pointmap, rays,
confidence, K и depth features. Числа и ограничение одного вида:
`UNIDEPTH_V2_CPU_2026-12-04.md`. Pi3X позднее также скачан и проверен
по опубликованному SHA; VGGT после возобновления загрузки также проверен.
Официальные исходники Pi3 и VGGT сохранены локально в `.lab/sources/`;
это ещё не означает наличие совместимого окружения или успешного inference.
