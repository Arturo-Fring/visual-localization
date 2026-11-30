# Sequential Small House localization

Base:5e34d04. User requests direct implementation; preserve prior experiments.

- [ ] Derive conservative configuration-space floor map from actual SDF collision meshes, including nested transforms, units, robot footprint and floor exclusion. Reject unsupported geometry.
- [ ] Freeze initial physical places/routes using collision-checked paths; validate execution with simulated youBot. Save evidence, graph JSON, trajectories and RGB/odom separate from GT.
- [ ] Collect distinct reference/validation/query robot runs with different speeds, directions and starts. Expand only along checked free-space paths.
- [ ] Add reusable VPR adapters for existing specialist models (EigenPlaces, SALAD/CosPlace as available), cache embeddings, preserve model/version/weights.
- [ ] Compare image, complete-graph temporal, physical graph, visual graph and physical+odometry inference using identical scores. Uniform initial prior, recovery mixture, explicit unknown/rejection; tune on validation only.
- [ ] Save probabilities, paths, graphs, node contents, edge evidence, matches, keyview selections and clear plots. Describe assumptions and limitations, run focused tests, review and commit intermediate milestones.

Constraints: no physical driver, preserve existing environments and recordings, one heavy job,400GB total and30GB system reserve. Camera teleport data are not traversal evidence. Ground truth only for simulation route controller/map authoring/evaluation, never online localization.
