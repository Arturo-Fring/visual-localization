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
    defense|defense-build|defense-check|guide|defense-trace)
        if [[ "$action" == guide ]]; then
            shift
            exec "$C" "$X/defense.py" guide "$@"
        fi
        if [[ "$action" == defense-trace ]]; then
            "$C" "$X/defense.py" trace replica office
            exec "$C" "$X/defense.py" audit
        fi
        if [[ "$action" == defense-check ]]; then
            "$C" "$X/defense.py" audit check
            "$C" "$X/defense.py" test
            for site in replica office; do "$R/rerun" rrd verify "$V/$site/defense.rrd"; done
            exec "$R/python" "$X/defense_view.py" check
        fi
        key=${2:-office}
        [[ "$key" == office || "$key" == replica ]] || exit 2
        tab=${3:-live}
        start=${4:-0}
        count=${5:-80}
        file="$V/$key/defense.rrd"
        if [[ $# -ge 3 ]]; then
            [[ "$tab" =~ ^(live|layers|survey|surface|points|edges|floor|places|match|track|route|flow|address|review)$ ]] || exit 2
            [[ "$start" =~ ^(0|[1-9][0-9]{0,3})$ && "$count" =~ ^[1-9][0-9]{0,3}$ ]] || exit 2
            (( start < 1800 )) || exit 2
            file="$V/$key/demo-$tab-$start.rrd"
        else
            count=0
        fi
        if [[ "$action" == defense-build || ! -s "$file" || $# -ge 5 ||
              "$X/defense_view.py" -nt "$file" || "$X/defense_layers.py" -nt "$file" ||
              "$V/$key/fresh.jsonl.gz" -nt "$file" || "$I/route_review.py" -nt "$file" ]]; then
            "$R/python" "$X/defense_view.py" "$key" "$tab" "$start" "$count"
            # Разная длина при одинаковых вкладке и старте даёт одно имя RRD.
            if (( count )); then printf '%s\n' "$count" >"$file.frames"; fi
        fi
        if [[ "$action" == defense ]];then exec "$R/rerun" "$file";fi ;;
    flow|record-flow)
        case "$key" in test|repeat|blind) ;; *) echo 'Укажите test, repeat или blind' >&2;exit 2;; esac
        if [[ "$action" == record-flow || ! -s "$Y/flow-$key.rrd" ]];then
            "$R/python" "$X/flow_view.py" "$key"
            "$R/python" "$X/flow_check.py" "$key"
        fi
        if [[ "$action" == flow ]];then exec "$R/rerun" "$Y/flow-$key.rrd";fi ;;
    show)
        if [[ ! -s "$Y/demo-$key.rrd" ]];then bash "$X/run.sh" record "$key";fi
        exec "$R/rerun" "$Y/demo-$key.rrd" ;;
    record) "$R/python" "$X/show.py" "$key" ;;
    verify)
        "$R/rerun" rrd verify "$Y/demo-$key.rrd"
        "$R/python" "$X/verify.py" "$key" ;;
    weights) "$C" "$X/restore.py" ;;
    guarded) exec "$G" "$X/guarded.py" "${2:-world}" "${3:-$Y/blind}" "${4:-192}" ;;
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
    blind)
        bash "$X/prepare_blind.sh"
        "$C" "$X/optical.py" blind
        "$C" "$X/transport_report.py" independence
        bash "$X/holdout.sh"
        "$C" "$X/compare.py" blind
        "$C" "$X/transport_report.py" blind ;;
    transport)
        "$C" "$X/optical.py" test repeat stress dev noisy room-office room-court room-apartment_0
        "$C" "$X/variants.py" test repeat stress dev noisy room-office room-court room-apartment_0
        "$G" "$X/interruptions.py" --transport >"$Y/transport_stream.jsonl"
        "$C" "$X/transport_report.py" development ;;
    field)
        "$G" "$X/field_test.py" >"$Y/field_test.jsonl"
        "$C" "$X/field_score.py" ;;
    graph-effect) "$C" "$X/graph_effect.py" "${2:-run}" ;;
    matched) "$C" "$X/matched.py" ;;
    outage) for half in cut east;do bash "$X/outage.sh" "$half";done; "$C" "$X/acquisition.py" cut east blind ;;
    check-guarded)
        bash "$X/run.sh" guarded cut "$Y/blind" 192 >"$Y/guarded.jsonl"
        bash "$X/run.sh" guarded east "$Y/blind" 384 >"$Y/guarded-east.jsonl"
        "$C" "$X/guarded_score.py" ;;
    check-flow)
        sha256sum -c docs/lab_evidence/relay/frozen.sha256
        "$C" "$X/transport_report.py" independence blind development
        "$C" "$X/field_score.py"
        "$C" "$X/guarded_score.py"
        "$C" "$X/descent.py"
        "$C" "$X/outage.py" audit
        RELAY_HALF=east "$C" "$X/outage.py" audit
        "$C" "$X/acquisition.py" cut east blind
        "$C" -c "from matched import report; report()"
        "$R/python" "$X/flow_check.py" test repeat blind
        for k in test repeat blind;do "$R/rerun" rrd verify "$Y/flow-$k.rrd";done ;;
    complete)
        for stage in all transport blind matched graph-effect field outage check-guarded;do bash "$X/run.sh" "$stage";done
        for k in test repeat blind;do bash "$X/run.sh" record-flow "$k";done
        bash "$X/run.sh" check-flow ;;
    all)
        for stage in data map fit evaluate transfer demos evidence check;do bash "$X/run.sh" "$stage";done ;;
    *) echo 'defense | defense-build | defense-trace | defense-check | guide | weights | guarded | check-guarded | flow | record-flow | blind | transport | matched | graph-effect | field | outage | check-flow | complete | show | live | data | map | fit | evaluate | transfer | demos | record | verify | evidence | check | all' >&2;exit 2 ;;
esac
