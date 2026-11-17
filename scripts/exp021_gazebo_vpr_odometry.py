#!/usr/bin/env python3
"""EXP-021: independent visual place scores vs graph vs wheel-odometry HMM.

REFERENCE: independent session with references.csv (GT allowed when authoring).
QUERY: sensors/derived ONLY during inference. Evaluation GT loaded afterwards,
only when --evaluate was explicitly given, into a separate output directory.

Uses the repository's existing ORB and DINOv2-CLS concepts, not a metric SLAM.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.topology import TopologicalMap, load_references
from uirs.methods.topological_fusion import CausalPlaceFilter, odometry_travel


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty predictions CSV")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DinoCLS:
    """Same ViT-S/14 CLS baseline and Resize((518,518)) as EXP-004."""
    def __init__(self):
        try:
            import torch
            import torch.nn.functional as F
            from PIL import Image
            from torchvision import transforms
        except ImportError as exc:
            raise RuntimeError("Install torch, torchvision, Pillow on Ubuntu host") from exc
        self.torch,self.F,self.Image=torch,F,Image
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.model=torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                                  trust_repo=True).to(self.device).eval()
        self.preprocess=transforms.Compose([
            transforms.Resize((518,518)),
            transforms.ToTensor(),
            transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
        ])

    def describe(self, path):
        with self.Image.open(path) as image:
            tensor=self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            result=self.model.forward_features(tensor)["x_norm_clstoken"]
            return self.F.normalize(result,p=2,dim=1)[0].cpu().numpy()

    def similarity(self, a, b):
        import numpy as np
        return float(np.dot(a,b))


class OrbBaseline:
    """EXP-001-style ORB + Hamming ratio; score normalized by keypoints."""
    def __init__(self):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install opencv-python on Ubuntu host") from exc
        self.cv2=cv2
        self.detector=cv2.ORB_create(nfeatures=1500)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)

    def describe(self,path):
        image=self.cv2.imread(str(path),self.cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        kp,des=self.detector.detectAndCompute(image,None)
        return len(kp),des

    def similarity(self,a,b):
        ka,da=a
        kb,db=b
        if da is None or db is None or len(db)<2:
            return 0.0
        groups=self.matcher.knnMatch(da,db,k=2)
        count=sum(1 for pair in groups
                  if len(pair)==2 and pair[0].distance < .75*pair[1].distance)
        return count/max(1,min(ka,kb))


def evaluate_later(predictions, test_dir, graph, output):
    """Only evaluation can access test GT; never called by the visual filter."""
    from exp021_prepare_references import closest_gt, label_pose
    gt=read_csv(test_dir/"evaluation/ground_truth.csv")
    gt.sort(key=lambda r:float(r["stamp"]))
    rows=[]
    status_counts={"labeled":0, "no_time_matched_GT":0,
                   "outside_known_areas":0, "ambiguous_area":0}
    for row in predictions:
        actual=closest_gt(gt,float(row["stamp"]))
        label=None
        if actual is None:
            status="no_time_matched_GT"
        else:
            x,y=float(actual["x"]),float(actual["y"])
            label=label_pose(x,y,graph)
            if label:
                status="labeled"
            else:
                within=sum(
                    math.hypot(x-node["anchor_xy_m"][0],
                               y-node["anchor_xy_m"][1]) <= node["radius_m"]
                    for node in graph.nodes.values()
                )
                status="ambiguous_area" if within else "outside_known_areas"
        status_counts[status]+=1
        rows.append({**row, "ground_truth_node_id":label or "unlabeled",
                     "evaluation_status":status})
    evaluable=[row for row in rows if row["ground_truth_node_id"]!="unlabeled"]
    metrics={"total_query_frames":len(rows),"evaluated_frames":len(evaluable),
             "unlabeled_or_boundary":len(rows)-len(evaluable),
             "evaluation_status_counts":status_counts,
             "gt_use":"evaluation_only; never used in matching, transitions, priors"}
    if not evaluable:
        metrics["warning"]=(
            "No evaluable query frames: check time synchronization and "
            "zone coverage using exp021_prepare_references.py --inspect. "
            "Accuracy is undefined, not zero."
        )
    for key in ("image_only","graph_only","odometry_fused"):
        metrics[key+"_top1_accuracy"]=(
            sum(row[key]==row["ground_truth_node_id"] for row in evaluable)/len(evaluable)
            if evaluable else None)
    evaluation=output/"evaluation"
    evaluation.mkdir(parents=True,exist_ok=True)
    write_csv(evaluation/"labeled_predictions.csv",rows)
    (evaluation/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-session",required=True,type=Path)
    p.add_argument("--query-session",required=True,type=Path)
    p.add_argument("--map",required=True,type=Path)
    p.add_argument("--model",choices=("orb","dinov2"),default="orb")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--temperature",type=float,default=None,
                   help="pseudo-likelihood temperature; tuning requires independent validation")
    p.add_argument("--motion-scale",type=float,default=1.0)
    p.add_argument("--max-frames",type=int,default=0,help="optional fast smoke")
    p.add_argument("--evaluate",action="store_true",
                   help="read evaluation-only GT AFTER inference, separately")
    args=p.parse_args()
    if args.reference_session.resolve()==args.query_session.resolve():
        p.error("Reference and query MUST come from different recordings")
    if args.max_frames<0 or args.motion_scale<=0:
        p.error("Invalid max-frames/motion-scale")
    tau=args.temperature if args.temperature is not None else (
        .04 if args.model=="dinov2" else .03)
    if tau<=0:
        p.error("Temperature must be positive")
    ref=args.reference_session.resolve()
    qry=args.query_session.resolve()
    out=args.output.resolve()
    if out.is_relative_to(ref) or out.is_relative_to(qry):
        p.error("Output must be separate from original recordings")

    graph=TopologicalMap.from_file(args.map)
    references=load_references(ref/"references.csv",graph,check_images=True)
    if any(item.run_id==qry.name for item in references):
        raise RuntimeError("Query run was used as reference: data leakage")
    frames=read_csv(qry/"derived/frames.csv")
    odom=read_csv(qry/"derived/odom.csv")
    if args.max_frames:
        frames=frames[:args.max_frames]
    if not frames or not odom:
        raise RuntimeError("Missing frames/odom in query recording")
    stamps=[float(frame["stamp"]) for frame in frames]
    if any(t<=0 for t in stamps) or stamps!=sorted(stamps):
        raise RuntimeError("Query frames must have increasing simulation time")
    odom.sort(key=lambda row:float(row["stamp"]))

    model=DinoCLS() if args.model=="dinov2" else OrbBaseline()
    ref_desc=[(item.node_id,item.image_path,model.describe(ref/item.image_path))
              for item in references]
    graph_filter=CausalPlaceFilter(graph,mode="graph",temperature=tau)
    odom_filter=CausalPlaceFilter(graph,mode="odometry",temperature=tau,
                                 motion_scale=args.motion_scale)
    single_filter=CausalPlaceFilter(graph,mode="image",temperature=tau)
    outputs=[]
    detailed=[]
    posteriors=[]  # inference-only time series; never contains Ground Truth
    started=time.perf_counter()
    prev=None
    for index,frame in enumerate(frames):
        stamp=float(frame["stamp"])
        description=model.describe(qry/frame["image_path"])
        scores={}
        for node in sorted(graph.nodes):
            node_refs=[model.similarity(description,vector)
                       for label,_,vector in ref_desc if label==node]
            scores[node]=max(node_refs) if node_refs else float("-inf")
        if not all(math.isfinite(v) for v in scores.values()):
            raise RuntimeError("Missing VPR reference scores")
        distance=0.0 if prev is None else odometry_travel(odom,prev,stamp)
        prev=stamp
        p0=single_filter.update(scores,distance_m=distance)
        p1=graph_filter.update(scores,distance_m=distance)
        p2=odom_filter.update(scores,distance_m=distance)
        for method,posterior in (("image_only",p0),("graph_only",p1),
                                 ("odometry_fused",p2)):
            for node in sorted(posterior):
                posteriors.append({
                    "stamp":frame["stamp"], "frame":frame["image_path"],
                    "method":method, "node_id":node,
                    "posterior":round(posterior[node],10),
                })
        best=lambda posterior:max(sorted(posterior),key=lambda node:posterior[node])
        outputs.append({
            "frame":frame["image_path"],"stamp":frame["stamp"],
            "odom_distance_since_last_frame_m":round(distance,7),
            "image_only":best(p0),"graph_only":best(p1),"odometry_fused":best(p2),
            "image_pseudo_confidence":round(max(p0.values()),5),
            "fused_pseudo_confidence":round(max(p2.values()),5),
        })
        detailed.append({"frame":frame["image_path"],"stamp":frame["stamp"],
                         **{node:round(scores[node],8) for node in sorted(scores)}})
        if index % 10 == 0:
            print("Processed %s/%s frames" % (index+1,len(frames)),flush=True)

    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"predictions.csv",outputs)
    write_csv(out/"place_scores.csv",detailed)
    write_csv(out/"posteriors.csv",posteriors)
    config={"experiment":"EXP-021", "reference_session":str(ref),
            "query_session":str(qry),"map_file":str(args.map.resolve()),
            "model":args.model,"temperature":tau,
            "motion_scale":args.motion_scale,"frame_count":len(outputs),
            "runtime_s":round(time.perf_counter()-started,3),
            "initial_belief":"uniform","GT_visible_during_inference":False,
            "posteriors_file":"posteriors.csv",
            "note":"Scores and posteriors are not calibrated probabilities of location."}
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(config,indent=2))
    if args.evaluate:
        print("EVALUATION ONLY:",json.dumps(
            evaluate_later(outputs,qry,graph,out),indent=2))


if __name__=="__main__":
    try:
        main()
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        print("ERROR:",exc,file=sys.stderr)
        sys.exit(1)
