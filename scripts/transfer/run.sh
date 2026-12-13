#!/usr/bin/env bash
# Из корня research-lab. Существующие карты Dust II читаются для калибровки и весов.
set -euo pipefail
source scripts/transfer/env.sh
mkdir -p "$D"
sites=(office apartment_0)
scripts="$Q/run.sh"
case "${1:-test}" in
  sources)
    bash "$Q/office.sh"
    python3 "$Q/download.py" 0 226
    python3 "$Q/unpack.py" apartment_0 apartment_1 apartment_2
    for repo in cvg/Hierarchical-Localization:hloc:c13273bd0ecc2917a35910fd843712a1c6243193 mingu6/TopometricLoc:TopometricLoc:4af72d8a4d888e8dc65a7541cc2b055a840b6d02; do
      IFS=: read -r remote dir commit <<< "$repo"
      if [[ ! -e "$D/$dir" ]];then
        git clone --no-checkout "https://github.com/$remote.git" "$D/$dir"
        git -C "$D/$dir" checkout --detach "$commit"
      fi
      [[ "$(git -C "$D/$dir" rev-parse HEAD)" == "$commit" ]]
    done ;;
  survey)
    g++ -O3 -shared -fPIC "$Q/order.cpp" -o "$D/order.so"
    for s in apartment_{0,1,2};do "$C" "$Q/mesh.py" "$s";done
    for s in office apartment_{0,1,2};do "$P" "$Q/floor.py" "$s";done
    for s in "${sites[@]}";do
      "$C" "$Q/survey.py" "$s"
      bash "$Q/build.sh" "$s"
    done
    for s in office apartment_0 apartment_1;do
      "$C" "$Q/streams.py" plan "$s"
      "$P" "$Q/streams.py" capture "$s"
      "$C" "$Q/vision.py" keys {dev,test}/"$s"
    done
    PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$Q/vision.py" images atlas/{office,apartment_0} {dev,test}/{office,apartment_0,apartment_1}
    "$ML" "$Q/predict.py" freeze ;;
  motion|metric)
    v=$1
    if [[ $v == metric ]]; then
      for stage in depth_graph verify_edges;do "$C" "$Q/$stage.py" "${sites[@]}";done
      graph=.lab/envs/opennavmap/bin/python
      "$graph" "$Q/optimize.py" "${sites[@]}"
      "$C" "$Q/check_poses.py" poses "${sites[@]}"
      for mode in sync stable;do
        "$graph" "$Q/sync.py" "$mode" "${sites[@]}"
        "$C" "$Q/check_poses.py" "$mode" "${sites[@]}"
      done
      "$C" "$Q/fuse.py" "${sites[@]}"
    fi
    for s in "${sites[@]}";do "$C" "$Q/mapping.py" "$v" "$s" geometry;done
    bash "$Q/field.sh" "$v"
    bash "$Q/revisit.sh" "$v"
    bash "$Q/test_map.sh" "$v" dev test
    "$C" "$Q/evaluate_transfer.py" "$v" dev
    if [[ $v == motion ]];then "$C" "$Q/evaluate_transfer.py" motion test;fi ;;
  fit)
    "$C" "$Q/boundary.py" plan
    "$P" "$Q/boundary.py" capture
    PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$Q/vision.py" images boundary
    "$ML" "$Q/adapt.py" fit
    "$C" "$Q/guard.py" freeze ;;
  evaluate)
    "$ML" "$Q/adapt.py" test
    "$C" "$Q/guard.py" test
    "$C" "$Q/evaluate_transfer.py" metric test
    bash "$Q/finite.sh"
    "$C" "$Q/evaluate_transfer.py" finite dev
    bash "$Q/stress.sh"
    bash "$Q/test_map.sh" finite stress
    bash "$Q/frontier.sh"
    for split in test stress;do
      "$ML" "$Q/adapt.py" "$split" finite
      "$C" "$Q/guard.py" "$split" finite
    done
    OPENBLAS_NUM_THREADS=1 "$ML" "$Q/topometric.py" finite test stress frontier
    "$C" "$Q/evaluate_transfer.py" finite test stress frontier
    "$C" "$Q/audit.py" ;;
  routes)
    for v in metric finite;do
      "$C" "$Q/routes.py" plan "$v"
      "$C" "$Q/routes.py" evaluate "$v"
    done ;;
  record|verify)
    for v in metric finite;do
      splits=(test stress)
      if [[ $v == finite ]];then splits+=(frontier);fi
      for split in "${splits[@]}";do
        if [[ $1 == record ]];then "$R/python" "$Q/record.py" "$split" "$v";fi
        "$R/rerun" rrd verify "$D/$v/$split/analysis.rrd"
        "$R/python" "$Q/check_record.py" "$split" "$v"
      done
    done ;;
  live) PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$Q/live.py" finite "${2:-guard}" ;;
  demo)
    "$C" "$Q/sample_live.py" > "$D/sample.jsonl"
    bash "$scripts" live guard < "$D/sample.jsonl" > "$D/live.jsonl"
    bash "$scripts" live temporal < "$D/sample.jsonl" > "$D/temporal.jsonl" ;;
  show) "$R/rerun" "$D/${3:-finite}/${2:-test}/analysis.rrd" ;;
  results) python3 "$Q/results.py" ;;
  test) "$C" "$Q/test_transfer.py" ;;
  summary) "$C" "$Q/summary.py" "${@:2}" ;;
  all)
    for stage in survey motion metric fit evaluate routes record demo test summary;do
      bash "$scripts" "$stage"
    done ;;
  *) echo 'sources | survey | motion | metric | fit | evaluate | routes | record | verify | live [guard|temporal] | demo | show [test|stress|frontier] [finite|metric] | test | summary | all' >&2;exit 2 ;;
esac
