# Independent Small House localization implementation plan

**Goal:** expand controlled data and measure held-out localization and geometry without GT leakage.
**Architecture:** reuse camera capture and serial queue. Separate RGB-only sensor manifests, reference annotations, validation/query truth, predictions and evaluation. Preserve all existing runs.
**Tech Stack:** existing Python, OpenCV/SIFT, PyCOLMAP, SciPy; isolated installed neural models.
**Spec:** user request 2026-11-29 and docs/EXPERIMENT_PROTOCOL.md.

Constraints: 400 GB total, >=30 GB system free, one heavy job, no physical robot or system environment changes. Only changed/current tests. User explicitly requests direct implementation; no further design gate.

## Task 1: data
- [ ] Generate fixed scenarios: 96 reference, 48 validation, 48 query; six spatial anchors, eight yaw angles, multiple heights; three distinct simulator runs.
- [ ] Define six disjoint experimental areas before evaluation; outside unknown. These are survey cells, not semantic rooms or proven free-space components.
- [ ] Verify hashes, quality, split disjointness; make RGB-only manifests excluding depth/poses and separate annotations.
## Task 2: localization
- [ ] Test ranking, unknown rejection, equal-budget selection and threshold graph construction.
- [ ] Compute RGB SIFT geometrically verified pair scores once; compare full/uniform/greedy keyviews at budgets 12,24,48 and graph thresholds 8,16,32.
- [ ] Choose rejection on validation only, freeze configurations before query evaluation; save all predictions and sensitivity plots.
## Task 3: geometry
- [ ] Prepare common RGB subset for PyCOLMAP, MASt3R, MapAnything with explicit calibration modes and model/source versions.
- [ ] Execute bounded reconstruction attempts sequentially. Save failures, estimates and evaluate separately.
- [ ] Test and execute pose graph optimization; compare with unoptimized forest. Include BA in PyCOLMAP reconstruction.
## Task 4: topology and candidates
- [ ] Keep physical edge evidence distinct from visual scores, reject unverified edges for routing.
- [ ] Prepare another official candidate with pinned source/license and artifact hashes, without duplicating weights.
## Verification and reporting
- [ ] Focused tests and actual run artifacts; no repeated historical audit.
- [ ] Update protocol, mathematical notes, state, reproducible commands and compact evidence; commit.

Review focus: split/GT leakage; fair budgets when greedy coverage saturates; unknown/tied zero scores; pose conventions/gauge and disconnected graphs; claimed traversability without evidence.


## Ledger 2026-11-30
Task 1 complete: three actual runs, 192 RGB-D captures, split audit and manifests.
Task 2 complete: RGB score matrices, 13 configurations, validation freeze and query evaluation.
Task 3 complete within pilot: three reconstruction attempts; COLMAP partial 2/6, neural 6/6;
RGB/RGB-D separate queues, pose graph comparison. Surface metrics and broader BA remain open.
Task 4 complete within pilot: XFeat source/weights/CPU verification; physical evidence validator.
Physical graph localization remains pending verified transitions; no fictitious edges introduced.
Independent review: zero-evidence Recall@3 finding fixed RED→GREEN; cheap evaluator rerun only.
Additional fix: COLMAP symlink names mapped by resolved path, RED→GREEN, existing model reexported.
Review minor: XFeat upstream auto-device selection overridden to CPU; new smoke attempt passed.
Historical suites not rerun per user instruction. Full-house coverage and final stack selection not claimed.
