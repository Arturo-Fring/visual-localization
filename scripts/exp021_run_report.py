#!/usr/bin/env python3
"""Run EXP-021 and render an evaluation report from two independent recordings.

Ground Truth remains evaluation-only: VPR/filtering runs first, then the
visualization tool reads the separate evaluation CSV.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def create_report(exp_dir):
    metrics=json.loads((exp_dir/"evaluation/metrics.json").read_text(encoding="utf-8"))
    viz=json.loads((exp_dir/"figures/visualization_summary.json").read_text(encoding="utf-8"))
    config=json.loads((exp_dir/"config.json").read_text(encoding="utf-8"))
    lines=[
        "# EXP-021 — Visual place localization evaluation",
        "",
        "**Source:** real Gazebo recordings, not generated example numbers.",
        "",
        "- Reference: `"+str(config["reference_session"])+"`",
        "- Query: `"+str(config["query_session"])+"`",
        "- VPR descriptor: `"+str(config["model"])+"`",
        "- Initial node prior: uniform (unknown start).",
        "- Ground Truth used only AFTER predictions for evaluation and plots.",
        "- Relative VPR posterior is not a calibrated location probability.",
        "",
        "## Top-1 accuracy on labeled query frames",
        "",
        "| Model | Top-1 |",
        "| --- | ---: |",
    ]
    for name in ("image_only","graph_only","odometry_fused"):
        value=metrics.get(name+"_top1_accuracy")
        text="not evaluable" if value is None else "%.2f%%" % (100*value)
        lines.append("| "+name+" | "+text+" |")
    lines.extend([
        "",
        "Evaluated frames: %d / %d." % (
            metrics["evaluated_frames"],metrics["total_query_frames"]),
        "Frames outside zones or close to borders: %d." %
            metrics["unlabeled_or_boundary"],
        "",
        "## Wheel odometry against Gazebo GT",
        "",
        "- Matched GT samples: %s / %s" % (
            viz["time_matched_gt_samples"],viz["gt_samples_total"]),
        "- Mean position error after one start alignment: %s m" % (
            viz["xy_error_mean_m"]),
        "- Maximum position error: %s m" % viz["xy_error_max_m"],
        "",
        "Note: Start alignment uses the first overlapping GT/odometry pose solely "
        "for evaluation; the estimator never sees GT.",
        "",
        "## Figures",
        "",
        "![Robot trajectory and known places](figures/trajectory.png)",
        "",
        "![Visual single-frame posterior](figures/probabilities_image_only.png)",
        "",
        "![Graph filter posterior](figures/probabilities_graph_only.png)",
        "",
        "![Graph and odometry posterior](figures/probabilities_odometry_fused.png)",
        "",
        "![Actual and predicted place timelines](figures/node_timeline.png)",
        "",
        "## Interpretation constraints",
        "",
        "The physical map is provisional. Clear SDF geometry does not prove that "
        "robot transitions between areas are traversable. The transition "
        "parameters and score temperature have not yet been calibrated on a "
        "separate validation recording. Do not tune on this query/test.",
        "",
    ])
    (exp_dir/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-session",type=Path,required=True)
    parser.add_argument("--query-session",type=Path,required=True)
    parser.add_argument("--map",type=Path,
                        default=ROOT/"examples/gazebo_room_v1/map.json")
    parser.add_argument("--model",choices=("orb","dinov2"),default="orb")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--temperature",type=float)
    parser.add_argument("--motion-scale",type=float,default=1.0)
    args=parser.parse_args()
    out=args.output.resolve()
    reference=args.reference_session.resolve()
    query=args.query_session.resolve()
    if reference==query:
        parser.error("Independent reference and query sessions required")
    for path in (reference/"references.csv",reference/"derived/frames.csv",
                 query/"derived/frames.csv",query/"derived/odom.csv",
                 query/"evaluation/ground_truth.csv"):
        if not path.is_file():
            parser.error("Missing input: "+str(path))
    if out.exists() and any(out.iterdir()):
        parser.error("Output already contains data; choose another directory")
    command=[sys.executable,str(ROOT/"scripts/exp021_gazebo_vpr_odometry.py"),
             "--reference-session",str(reference),
             "--query-session",str(query),"--map",str(args.map.resolve()),
             "--model",args.model,"--output",str(out),
             "--motion-scale",str(args.motion_scale),"--evaluate"]
    if args.temperature is not None:
        command.extend(["--temperature",str(args.temperature)])
    subprocess.run(command,check=True)
    subprocess.run([
        sys.executable,str(ROOT/"scripts/exp021_visualize.py"),
        "--experiment",str(out),"--query-session",str(query),
        "--map",str(args.map.resolve())
    ],check=True)
    create_report(out)
    print("\nREPORT:",out/"REPORT.md")
    print("FIGURES:",out/"figures")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as error:
        print("ERROR:",error,file=sys.stderr)
        sys.exit(1)
