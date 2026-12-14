#!/usr/bin/env bash
# Все команды запускаются из research-lab. Предпосылки описаны в docs/RELAY.md.
set -euo pipefail
source scripts/relay/env.sh
action=${1:-show}
key=${2:-repeat}
sets=(world train dev test noisy stress aug repeat ood-office ood-apartment_0)
if [[ "$action" =~ ^(show|record|verify)$ && "$key" != test && "$key" != repeat ]];then
    echo 'Укажите repeat или test' >&2
    exit 2
fi
case "$action" in
    show)
        if [[ ! -s "$Y/demo-$key.rrd" ]];then bash "$X/run.sh" record "$key";fi
        exec "$R/rerun" "$Y/demo-$key.rrd" ;;
    record) "$R/python" "$X/show.py" "$key" ;;
    verify)
        "$R/rerun" rrd verify "$Y/demo-$key.rrd"
        "$R/python" "$X/verify.py" "$key" ;;
    live) exec "$G" "$X/online.py" "${2:-world}" "${3:-$Y/test}" "${4:-160}" "${@:5}" ;;
    data)
        "$C" "$X/collect.py" plan
        "$P" "$X/collect.py" render
        "$C" "$X/conditions.py"
        "$C" "$X/second.py" plan
        "$P" "$X/second.py" render ;;
    map)
        "$G" "$X/encode.py" "${sets[@]}"
        "$G" "$X/pairs.py" "${sets[@]}"
        for k in links visibility inspect_map atlas_links overlap validate;do "$C" "$X/$k.py";done ;;
    fit)
        "$C" "$X/propose.py" train dev
        "$C" "$X/assess_relay.py" train dev
        "$C" "$X/track.py" train aug dev noisy
        "$C" "$X/relations.py" train aug dev noisy
        "$G" "$X/learn.py" train
        "$G" "$X/learn.py" train aug
        "$G" "$X/decide.py" clean dev noisy
        "$C" "$X/metrics.py" clean dev noisy ;;
    evaluate)
        bash "$X/experiment.sh" dev noisy dev_12 noisy_12 test test_12 stress stress_12 ood-office ood-apartment_0 repeat repeat_12
        "$C" "$X/compare.py" dev noisy test stress repeat
        "$C" "$X/sweep.py" dev noisy test stress >"$Y/thresholds.txt"
        "$C" "$X/inspect_address.py" dev noisy test stress repeat >"$Y/addresses.txt"
        bash "$X/run.sh" live world "$Y/test" 160 legacy >"$Y/live.jsonl"
        "$C" "$X/summary.py" test stress repeat
        "$G" "$X/interruptions.py" >"$Y/interruptions.jsonl" ;;
    transfer)
        "$C" "$X/room_index.py" court rooms
        "$G" "$X/room_retrieve.py" court rooms
        for site in court office apartment_0;do
            bash "$X/transfer.sh" "$site"
            model=rooms
            if [[ "$site" == court ]];then model=court;fi
            bash "$X/run.sh" live "$model" "$V/drives/$site" 40 legacy >"$Y/live-$site.jsonl"
        done ;;
    evidence) "$C" "$X/report.py" ;;
    check)
        "$C" "$X/validate.py"
        "$C" "$X/report.py" --check
        for k in test repeat;do bash "$X/run.sh" verify "$k";done ;;
    demos)
        "$C" "$X/debug_trace.py"
        for k in test repeat;do bash "$X/run.sh" record "$k";done ;;
    all)
        for stage in data map fit evaluate transfer demos evidence check;do bash "$X/run.sh" "$stage";done ;;
    *) echo 'show | live | data | map | fit | evaluate | transfer | demos | record | verify | evidence | check | all' >&2;exit 2 ;;
esac
