#!/usr/bin/env python3
"""Show actual place hypotheses and edge decisions on one Rerun timeline."""

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as bp

from lab_bookstore_rerun import OUT as DATA, WHITE, canvas, read, rgb

OUT = DATA / 'topology'
PHYSICAL = (30, 78, 126)
COVIS = (2, 115, 116)
ALIASES = (164, 84, 34)
FRAME = (189, 74, 39)
CONSENSUS = (20, 118, 83)
SEQUENCE = (94, 65, 156)
MUTED = (119, 130, 141)
INK = (35, 44, 58)
WEAK = (133, 148, 157, 70)


def layers(name, origin, contents='$origin/**', bounds=None):
    return bp.Spatial2DView(name=name, origin=origin, contents=contents, background=WHITE, visual_bounds=bounds)


def blueprint(active_tab=0, place_evidence=False):
    def detection(name, mode):
        return bp.Horizontal(
            layers('Bookstore places', '/places', ['+ /places/map/**', f'+ /places/{mode}/**']),
            bp.Vertical(canvas('Current RGB', '/inspection/rgb'),
                        layers('Hypotheses · older → current', f'/compatibility/{mode}',
                               bounds=bp.VisualBounds2D(x_range=[-11.6, 2.2], y_range=[-.65, 5.2])),
                        row_shares=[1, 1.22]),
            bp.Vertical(bp.TextDocumentView(name='Frame decision', origin=f'/decision/{mode}'),
                        bp.TextDocumentView(name='Layer key', origin='/legend'), row_shares=[1.55, 1]),
            column_shares=[1.4, 1.25, 1], name=name,
        )
    evaluation = bp.Horizontal(
        layers('Evaluation only · surveyed places', '/scoring_map'),
        bp.TimeSeriesView(name='Correct on covered observations', origin='/scoring'),
        column_shares=[1, 1], name='Evaluation',
    )
    tabs = [detection('RGB + route', 'rgb_route'), detection('RGB + wheel', 'joint'), evaluation]
    if place_evidence:
        tabs.append(bp.Horizontal(
            layers('Place hypotheses', '/places', ['+ /places/map/**', '+ /places/place_evidence/**']),
            bp.Vertical(canvas('Current RGB', '/inspection/rgb'),
                        bp.BarChartView(name='Probability by place index', origin='/place_evidence/scores',
                                        plot_legend=bp.PlotLegend(visible=False)),
                        row_shares=[1, 1]),
            bp.TextDocumentView(name='Frame evidence', origin='/place_evidence/report'),
            column_shares=[1.28, 1.25, 1], name='Place evidence',
        ))
    return bp.Blueprint(bp.Tabs(*tabs, active_tab=active_tab),
                        bp.TimePanel(timeline='localization_s', expanded=False),
                        bp.BlueprintPanel(expanded=False), bp.SelectionPanel(expanded=False),
                        auto_layout=False, auto_views=False)


def strokes(path, lines, color, width, order, *, pattern=None, static=False):
    strips = []
    for a, b in lines:
        length = np.linalg.norm(b - a)
        if pattern is None or length == 0:
            strips.append([a, b])
        else:
            dash, gap = pattern
            for start in np.arange(0., length, dash + gap):
                strips.append([a + (b-a) * start / length, a + (b-a) * min(start+dash, length) / length])
    rr.log(path, rr.LineStrips2D(np.asarray(strips).reshape(-1, 2, 2), colors=color,
                                 radii=rr.Radius.ui_points(width), draw_order=order), static=static)


def base_map(mapping, ambiguity):
    xy = np.asarray(mapping['camera_xy']) * [1, -1]
    centers = np.asarray(mapping['centers']) * [1, -1]
    labels = mapping['camera_places']
    layers = [('traversed', 'place_traversals', PHYSICAL, .91, None, 1),
              ('covisibility', 'camera_covis', COVIS, .72, (.16, .08), 2),
              ('visual_aliases', 'place_alias', ALIASES, .62, (.025, .14), 0),
              ('candidate_revisits', 'revisit_links', MUTED, .67, (.05, .06), 2)]
    for title, key, color, width, pattern, order in layers:
        source = xy if key in ('camera_covis', 'revisit_links') else centers
        strokes(f'places/map/{title}', [(source[a], source[b]) for a, b, *_ in mapping[key]],
                color, width, order, pattern=pattern, static=True)
    strokes('places/map/observed_confusion', [(centers[a], centers[b]) for a,b,_ in ambiguity],
            (164,84,34,120), .56, 0, pattern=(.025,.14), static=True)
    rr.log('places/map/Cameras', rr.Points2D(xy, colors=MUTED, radii=rr.Radius.ui_points(2.), draw_order=3), static=True)
    rr.log('places/map/Places', rr.Points2D(centers, labels=[f'P{i:02d}' for i in range(len(centers))],
           colors=PHYSICAL, radii=rr.Radius.ui_points(4.), draw_order=4, show_labels=False), static=True)
    rr.log('scoring_map/Places', rr.Points2D(centers, labels=[f'P{i:02d}' for i in range(len(centers))],
           colors=MUTED, radii=rr.Radius.ui_points(3.), draw_order=1, show_labels=True), static=True)
    strokes('scoring_map/Traversed', [(centers[a], centers[b]) for a,b in mapping['place_traversals']], PHYSICAL, .8, 0, static=True)
    for layer in ('place_traversals', 'place_covis', 'place_alias'):
        rr.log(f'graphs/{layer}', rr.GraphNodes([f'P{i:02d}' for i in range(len(centers))], positions=centers*70,
               colors=INK, show_labels=False, radii=4), rr.GraphEdges(
                   [(f'P{a:02d}', f'P{b:02d}') for a,b in mapping[layer]], graph_type='undirected'), static=True)
    rr.log('legend', rr.TextDocument(
        '**Map** · blue traversed, teal covisible, brown dotted aliases, grey dashed revisits.\n\n'
        '**Markers** · orange frame PnP, green consensus, purple view sequence on RGB + wheel.\n\n'
        '**Window** · green selected, grey compatible, brown route rejected, orange motion rejected.',
        media_type=rr.MediaType.MARKDOWN), static=True)
    return centers


def plot_decision(row, index, centers, mode):
    record = row['rgb_route'] if mode == 'rgb_route' else row
    map_path = f'places/{mode}'
    graph_path = f'compatibility/{mode}'
    rr.log(map_path, rr.Clear(recursive=True))
    view = row['view_sequence'][0]['place']
    shown = set()
    markers = [('Consensus', record['chosen'], CONSENSUS, 5., 9), ('Frame_only', row['frame_only'], FRAME, 7., 8)]
    if mode == 'joint':
        markers.append(('Sequence', view, SEQUENCE, 8.5, 7))
    for name, place, color, size, order in markers:
        if place >= 0:
            rr.log(f'{map_path}/{name}', rr.Points2D([centers[place]], colors=color,
                   radii=rr.Radius.ui_points(size), draw_order=order, labels=[f'P{place:02d}'],
                   show_labels=place not in shown), rr.AnyValues(place=place))
            shown.add(place)
    coords, texts, colors = {}, [], []
    best = next((h for h in record['candidates'] if h['reference'] == record['chosen_reference']), None)
    clique = set(map(tuple, best['clique'])) if best else set()
    if best:
        supported_places = [row['window'][str(t)][str(camera)] for t,camera in best['clique']]
        strokes(f'{map_path}/supported_walk', [(centers[a], centers[b]) for a,b in zip(supported_places[:-1], supported_places[1:]) if a != b],
                CONSENSUS, .82, 5)
    for frame, observations in row['window'].items():
        t = int(frame)
        for rank, (reference, place) in enumerate(observations.items()):
            node = (t, int(reference))
            coords[node] = np.array([(t - index) * 2.65, rank * 1.16])
            texts.append(f'K{int(reference):02d}' if t == index else '')
            colors.append(CONSENSUS if node in clique else FRAME if t == index else MUTED)
    rr.log(f'{graph_path}/Hypotheses', rr.Points2D(np.asarray(list(coords.values())).reshape(-1,2),
           colors=np.asarray(colors, dtype=np.uint8).reshape(-1,3), radii=rr.Radius.ui_points(3.2),
           labels=texts, show_labels=True, draw_order=6))
    accepted, other = [], []
    for a, b in record['edges']:
        p, q = tuple(a), tuple(b)
        (accepted if {p,q} <= clique else other).append((coords[p], coords[q]))
    strokes(f'{graph_path}/Compatible', other, WEAK, .45, 1)
    strokes(f'{graph_path}/Selected', accepted, CONSENSUS, 1.1, 3)
    # Draw failed edges to the frame-only leader from the immediately preceding observation.
    route, motion = [], []
    ref0 = record['candidates'][0]['reference'] if record['candidates'] else None
    for (a,b), _, _, route_ok, motion_ok, _, _ in record['gates']:
        if a[0] == index - 1 and b[1] == ref0:
            if not route_ok:
                route.append((coords[tuple(a)], coords[tuple(b)]))
            elif motion_ok is False:
                motion.append((coords[tuple(a)], coords[tuple(b)]))
    strokes(f'{graph_path}/Route_rejected', route, ALIASES, .65, 2, pattern=(.06,.16))
    strokes(f'{graph_path}/Motion_rejected', motion, FRAME, .65, 2, pattern=(.19,.12))
    name = lambda p: f'P{p:02d}' if p >= 0 else '—'
    state = {'accepted': 'Accepted', 'ambiguous': 'Ambiguous places',
             'insufficient_support': 'Insufficient support'}[record['state']]
    control, key = ('Euclidean', 'rgb_euclidean') if mode == 'rgb_route' else ('Distance + yaw', 'unsigned')
    report = [f'**{row["time_s"]:.2f} s · {state}**', '',
              f'Frame **{name(row["frame_only"])}** → Consensus **{name(record["chosen"])}**', '',
              f'{control} **{name(row["hypotheses"][key])}**'
              + (f' · View sequence **{name(view)}**' if mode == 'joint' else ''), '']
    if best and best['reference'] != ref0:
        gate = next((g for g in reversed(record['gates']) if g[0][1][1] == ref0 and tuple(g[0][0]) in clique
                     and (not g[3] or g[4] is False)), None)
        if gate is not None:
            pair, error, yaw, route_ok, _, distance, limit = gate
            previous = pair[0][1]
            chosen = next(g for g in record['gates'] if g[0][0] == pair[0] and g[0][1][1] == best['reference'])
            report += [f'**From K{previous:02d} in the window**', '']
            if not route_ok:
                path_note = (f'K{best["reference"]:02d} shares the same map anchor.' if chosen[5] < .005
                             else f'K{best["reference"]:02d} needs {chosen[5]:.2f} m.')
                report.append(f'K{ref0:02d} needs {distance:.2f} m · budget {limit:.2f} m. {path_note}')
            else:
                report.append(f'K{ref0:02d} differs by {error:.2f} m and {yaw:.0f}° from wheel motion. '
                              f'K{best["reference"]:02d} differs by {chosen[1]:.2f} m and {chosen[2]:.0f}°.')
    if record['candidates']:
        report += ['', '| Ref | Place | Inliers | Frames |', '|:--|:--|--:|--:|']
        visible = record['candidates'][:2]
        if best and best not in visible:
            visible = [visible[0], best]
        report += [f'| K{h["reference"]:02d} | {name(h["place"])} | {h["inliers"]} | {h["support"]} |' for h in visible]
    rr.log(f'decision/{mode}', rr.TextDocument('\n'.join(report), media_type=rr.MediaType.MARKDOWN))


def log_place_evidence(row, centers, mapping):
    predictions = row['predictions']
    path = 'places/place_evidence'
    rr.log(path, rr.Clear(recursive=True))
    variants = [('RGB', 'rgb', 'rgb_probabilities', FRAME, 8.),
                ('RGB_PnP', 'rgb_optional', 'fused_probabilities', CONSENSUS, 6.),
                ('RGB_PnP_covis', 'rgb_optional_covis', 'covis_probabilities', SEQUENCE, 4.)]
    shown = set()
    for rank, (name, method, scores, color, size) in enumerate(variants):
        p = predictions[method]
        rr.log(f'{path}/{name}', rr.Points2D([centers[p]], colors=color, radii=rr.Radius.ui_points(size),
               labels=[f'P{p:02d}'], show_labels=p not in shown, draw_order=7+rank))
        shown.add(p)
        values = row[scores]
        abscissa = np.arange(len(centers), dtype=np.float32) + (rank-1)*.25
        rr.log(f'place_evidence/scores/{name}', rr.BarChart(np.asarray(values, dtype=np.float32), color=color,
               abscissa=abscissa, widths=np.full(len(values), .22, dtype=np.float32)))
    vis_place = predictions['rgb_optional_covis']
    incident = [e for e in mapping['place_covis'] if vis_place in e]
    strokes(f'{path}/Covis_contributors', [(centers[a], centers[b]) for a,b in incident], SEQUENCE, 1.2, 6,
            pattern=(.15,.06))
    fusion_place = predictions['rgb_optional']
    if fusion_place != vis_place:
        competing = [e for e in mapping['place_covis'] if fusion_place in e]
        strokes(f'{path}/Covis_competing', [(centers[a], centers[b]) for a,b in competing], FRAME, .95, 6,
                pattern=(.15,.06))
    status = lambda x: f'P{x:02d}' if x >= 0 else '—'
    report = [f'**{row["time_s"]:.2f} s**', '',
              f'RGB **{status(predictions["rgb"])}** · +PnP **{status(predictions["rgb_optional"])}** · '
              f'+Covis **{status(vis_place)}**', '', 'Orange RGB · green +PnP · purple +Covis', '',
              f'PnP gate **{status(predictions["frame_pnp"])}** · '
              f'Previous route consensus **{status(predictions["prior_rgb_route"])}**', '']
    if 'rgb_survey_optional_covis' in predictions:
        report.extend([f'All survey views +PnP +Covis **{status(predictions["rgb_survey_optional_covis"])}**', ''])
    if fusion_place != vis_place:
        delta = row['covis_delta_logit']
        neutral = predictions['rgb_optional_covis_neutral']
        report.extend([f'Graph neutralized **{status(neutral)}** · '
                       f'logit adjustment {status(fusion_place)} **{delta[fusion_place]:+.2f}**, '
                       f'{status(vis_place)} **{delta[vis_place]:+.2f}**', ''])
    table = list(dict.fromkeys([predictions[k] for k in ('rgb', 'rgb_optional', 'rgb_optional_covis')] +
                              np.argsort(-np.asarray(row['covis_probabilities']), kind='stable')[:3].tolist()))[:5]
    report.extend(['| Place | RGB | +PnP | +Covis |', '|:--|--:|--:|--:|'])
    for p in table:
        report.append(f'| P{p:02d} | {row["rgb_probabilities"][p]:.2f} | {row["fused_probabilities"][p]:.2f} | '
                      f'{row["covis_probabilities"][p]:.2f} |')
    report.extend(['', '**Geometry supporting these places**', ''])
    confirmed = [h for h in row['ranked_geometry'] if h['place'] in table]
    detail = [f'P{h["place"]:02d} via K{h["reference"]:02d} ({h["inliers"]} inliers)' for h in confirmed[:3]]
    report.append(' · '.join(detail) if detail else 'Appearance evidence only for the displayed places.')
    rr.log('place_evidence/report', rr.TextDocument('\n'.join(report), media_type=rr.MediaType.MARKDOWN))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('dev', 'eval', 'graph'), default='graph')
    p.add_argument('--out', type=Path)
    p.add_argument('--frame', type=int, help='Focus the recording on a single measured decision')
    tabs = ('route', 'wheel', 'evaluation', 'evidence')
    p.add_argument('--tab', choices=tabs)
    p.add_argument('--place-evidence', action='store_true', help='Add the place-evidence view to the same recording')
    args = p.parse_args()
    mapping = read(OUT/'map.json')
    rows = read(OUT/f'{args.phase}-hypotheses.json')
    labels = read(OUT/f'{args.phase}-labels.json')
    extended = args.place_evidence or args.tab == 'evidence'
    observations = read(OUT/'place-evidence'/f'{args.phase}-decisions.json') if extended else None
    output = args.out or (OUT/'place-evidence/bookstore-place-evidence.rrd' if extended else OUT/'bookstore-topology.rrd')
    tab = args.tab or ('evidence' if extended else 'route')
    if args.frame is not None and not 0 <= args.frame < len(rows):
        p.error('--frame does not identify a recorded frame')
    rr.init('bookstore_topological_localization', spawn=False)
    rr.save(output, default_blueprint=blueprint(tabs.index(tab), extended))
    centers = base_map(mapping, read(OUT/'development_ambiguity.json'))
    for key, name, color in (('frame','Frame PnP',FRAME), ('consensus','Consensus',CONSENSUS), ('sequence','View sequence',SEQUENCE)):
        rr.log(f'scoring/{key}', rr.SeriesLines(names=name, colors=color), static=True)
    for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
        if args.frame is not None and i != args.frame:
            continue
        rr.set_time('localization_s', duration=row['time_s'])
        for mode in ('rgb_route', 'joint'):
            plot_decision(row, i, centers, mode)
        if observations is not None:
            if observations[i]['stamp'] != row['stamp']:
                raise ValueError(f'Stamp mismatch in place evidence at frame {i}')
            log_place_evidence(observations[i], centers, mapping)
        rr.log('inspection/rgb', rgb(DATA/args.phase/f'{row["stamp"]}.png'))
        rr.log('scoring_map/Measured_label', rr.Clear(recursive=False))
        if label['inside']:
            rr.log('scoring_map/Measured_label', rr.Points2D([centers[label['place']]], colors=INK,
                   radii=rr.Radius.ui_points(7.), draw_order=5))
            for key, result in (('frame',row['frame_only']), ('consensus',row['chosen']), ('sequence',row['view_sequence'][0]['place'])):
                rr.log(f'scoring/{key}', rr.Scalars(int(result == label['place'])))
    rr.get_data_recording().flush()
    print(output)


if __name__ == '__main__':
    main()
