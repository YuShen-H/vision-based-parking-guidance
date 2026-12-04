"""Build the 50-scene route demo, metrics tables and presentation figures."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, patheffects, pyplot as plt
from matplotlib.patches import Rectangle

from evaluate_routes import METHODS, summarize
from prepare_batch import BATCH, BEVS, STATES
from prepare_data import DIST, read_json


METHOD_LABELS = ('A*', 'Neural A*')
METHOD_COLORS = ('#1665a2', '#a74b81')
INK = '#172a3b'
DETECTION_COMMIT = 'fa2b95ebd1a9539d46b6f7daa23f8d91233b0b24'
REPO = 'https://github.com/YuShen-H/vision-based-parking-guidance'


def percent(count, total):
    return 100 * count / total if total else 0.0


def calculate(scenes, routes):
    states = Counter((state, scene['ground_truth'][slot])
                     for scene in scenes for slot, state in scene['detection'].items())
    candidates = [slot for scene in scenes for slot, state in scene['detection'].items() if state == 'empty']
    values = {f'predicted_{state}': sum(states[state, truth] for truth in ('empty', 'occupied')) for state in STATES}
    values.update({
        'scenes': len(scenes),
        'ground_truth_empty': sum(states[state, 'empty'] for state in STATES),
        'confirmed_empty': states['empty', 'empty'],
        'false_empty': states['empty', 'occupied'],
        'missed_empty': states['occupied', 'empty'] + states['unknown', 'empty'],
        'false_empty_pct': round(percent(states['empty', 'occupied'], len(candidates)), 4),
    })
    for method, result in summarize(routes, candidates).items():
        values.update({f'{method}_{key}': result[key]
                       for key in ('legal_routes', 'shortest_routes', 'mean_distance', 'mean_expanded_nodes')})
        values[f'{method}_shortest_pct'] = round(percent(result['shortest_routes'], result['total']), 4)
    return values


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_demo(out, inputs, routes, default_slot):
    dist = out / 'dist'
    dist.mkdir(exist_ok=True)
    for filename in ('app.js', 'routing.js', 'styles.css', 'index.html'):
        shutil.copyfile(DIST / filename, dist / filename)
    data = {key: inputs[key] for key in ('width', 'height', 'nodes', 'edges', 'slots')}
    data['scenes'] = [{key: scene[key] for key in ('id', 'label', 'level', 'image', 'detection')}
                      for scene in inputs['scenes']]
    data['neuralRoutes'] = {slot: result['neural_astar'] for slot, result in routes.items()}
    data['defaultSlot'] = default_slot
    for scene in data['scenes']:
        target = dist / scene['image']
        target.parent.mkdir(parents=True, exist_ok=True)
        source = BEVS / scene['id'] / 'bev.png'
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
    (dist / 'navigation-data.js').write_text(
        f'globalThis.navigationData = {json.dumps(data, ensure_ascii=False, separators=(",", ":"))};\n',
        encoding='utf-8',
    )


def save_figure(figure, path):
    figure.savefig(path, dpi=180, facecolor='white')
    plt.close(figure)


def route_metrics_chart(path, overall):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    figure.suptitle('A* 與 Neural A* 路徑表現', color=INK, fontsize=18, fontweight='bold')
    panels = (('shortest_pct', '最短路線比例', '%', 112),
              ('mean_distance', '平均路徑長度', '場景單位', 20),
              ('mean_expanded_nodes', '平均擴展節點數', '節點', 38))
    for axis, (key, title, unit, limit) in zip(axes, panels):
        values = [overall[f'{method}_{key}'] for method in METHODS]
        bars = axis.bar(METHOD_LABELS, values, width=.55, color=METHOD_COLORS)
        axis.bar_label(bars, labels=[f'{value:.2f}' for value in values], fontsize=10, padding=4, color=INK)
        axis.set(title=title, ylabel=unit, ylim=(0, limit))
        axis.set_axisbelow(True)
        axis.yaxis.grid(color='#e1e9ef')
        axis.spines[['top', 'right']].set_visible(False)
    save_figure(figure, path)


def availability_chart(path, levels):
    figure, (cases, risks) = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=(1.45, 1), layout='constrained')
    figure.suptitle('辨識為空位的導航候選，按 Blender 真值核對', color=INK, fontsize=17, fontweight='bold')
    labels = [row['level'] for row in levels]
    confirmed = [row['confirmed_empty'] for row in levels]
    false = [row['false_empty'] for row in levels]
    cases.barh(labels, confirmed, color='#177565', label='確實空位')
    cases.barh(labels, false, left=confirmed, color='#c24d3a', label='實際有車')
    for y, row in enumerate(levels):
        cases.text(row['predicted_empty'] + 9, y, f'{row["predicted_empty"]}', va='center', color=INK)
    cases.set(xlabel='候選車位次數', xlim=(0, max(row['predicted_empty'] for row in levels) * 1.11))
    cases.legend(loc='lower right', frameon=False)
    bars = risks.barh(labels, [row['false_empty_pct'] for row in levels], color='#c24d3a')
    risks.bar_label(bars, labels=[f'{row["false_empty_pct"]:.2f}%  ({row["false_empty"]})' for row in levels],
                    color=INK, padding=6, fontsize=10)
    risks.set(xlabel='候選車位中實際有車的比例 (%)', xlim=(0, 27))
    for axis in (cases, risks):
        axis.invert_yaxis()
        axis.set_axisbelow(True)
        axis.xaxis.grid(color='#e1e9ef')
        axis.spines[['top', 'right']].set_visible(False)
    save_figure(figure, path)


def route_example(path, inputs, scene, slot, comparison):
    from matplotlib.image import imread

    image = imread(BEVS / scene['id'] / 'bev.png')
    figure, axes = plt.subplots(1, 2, figsize=(9, 6.8), layout='constrained')
    figure.suptitle(f'{scene["label"]}｜從入口前往 {slot["id"]}', fontsize=17, color=INK, fontweight='bold')
    target = inputs['nodes'][slot['target']]
    entry = inputs['nodes'][inputs['start_node']]
    left, top, right, bottom = slot['bounds']
    for axis, method, label, color in zip(axes, METHODS, METHOD_LABELS, ('#ffdf65', '#79e9f5')):
        route = comparison[method]
        points = [inputs['nodes'][key] for key in route['node_ids']]
        xs, ys = zip(*points)
        axis.imshow(image)
        axis.plot(xs, ys, color=color, linewidth=2.5, solid_capstyle='round', solid_joinstyle='round',
                  path_effects=[patheffects.Stroke(linewidth=5, foreground='#172433'), patheffects.Normal()])
        for index in range(3, len(points) - 2, 4):
            x, y = points[index]
            x0, y0 = points[index - 1]
            axis.annotate('', xy=(x, y), xytext=(.45*x0 + .55*x, .45*y0 + .55*y),
                          arrowprops={'arrowstyle': '-|>', 'color': color, 'linewidth': 2, 'mutation_scale': 11,
                                      'path_effects': [patheffects.withStroke(linewidth=3, foreground='#172433')]})
        axis.add_patch(Rectangle((left, top), right-left, bottom-top, linewidth=1.5, edgecolor=color, facecolor='none'))
        axis.scatter([entry[0], target[0]], [entry[1], target[1]], s=31,
                     color=color, edgecolors='#172433', linewidths=1.2, zorder=5)
        for point, text, offset in ((entry, '入口', (9, 6)), (target, slot['id'], (9, -13))):
            axis.annotate(text, point, xytext=offset, textcoords='offset points', fontsize=9, color='white',
                          bbox={'boxstyle': 'round,pad=.23', 'fc': '#172433', 'ec': 'none', 'alpha': .95})
        axis.set_title(f'{label}　{route["distance_world"]:.2f} 場景單位', loc='center', color=INK, fontsize=12)
        axis.set_axis_off()
    save_figure(figure, path)


def report_text(overall, levels, summary, example):
    vehicle_count = overall['false_empty']
    total = overall['predicted_empty']
    astar_dist, neural_dist = (overall[f'{name}_mean_distance'] for name in METHODS)
    astar_nodes, neural_nodes = (overall[f'{name}_mean_expanded_nodes'] for name in METHODS)
    source = f'{REPO}/tree/{DETECTION_COMMIT}/experiments/detect_result_scene04_all_50_unet'
    lines = [
        '# 04 版停車路徑規劃成果',
        '',
        f'50 個 Blender 模擬場景共 {total:,} 次空位候選。A* 和 Neural A* 均找到符合車道方向的路線。',
        f'A* 全數為最短路線。Neural A* 平均少擴展 {percent(astar_nodes-neural_nodes, astar_nodes):.2f}% 的節點，'
        f'路徑平均長 {percent(neural_dist-astar_dist, astar_dist):.2f}%。',
        '',
        '[開啟離線操作展示](dist/index.html)',
        '',
        '## 路徑比較',
        '',
        '| 方法 | 合法路線 | 最短路線 | 平均距離（場景單位） | 平均擴展節點 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for method, name in zip(METHODS, METHOD_LABELS):
        lines.append(
            f'| {name} | {overall[f"{method}_legal_routes"]:,}/{total:,} | '
            f'{overall[f"{method}_shortest_routes"]:,}/{total:,}（{overall[f"{method}_shortest_pct"]:.2f}%） | '
            f'{overall[f"{method}_mean_distance"]:.2f} | {overall[f"{method}_mean_expanded_nodes"]:.2f} |'
        )
    unique = summary['unique_destinations']
    lines.extend([
        '',
        f'以 {unique["astar"]["total"]} 個車格各計一次，A* 有 {unique["astar"]["shortest_routes"]} 條最短路線，'
        f'Neural A* 有 {unique["neural_astar"]["shortest_routes"]} 條。',
        '',
        '![A* 與 Neural A* 指標對照](figures/route-metrics.png)',
        '',
        '## 候選車位的真值核對',
        '',
        f'依車格編號比對 Blender 真值後，{total:,} 次候選有 {vehicle_count} 次實際有車'
        f'（{overall["false_empty_pct"]:.2f}%）。兩個方法共用同一批候選車位，兩者都會為這些誤判產生幾何上合法的路線。',
        'L5 的誤判最多。展示頁的車位狀態取自模型的離線辨識結果。',
        '',
        '| 占用等級 | 場景 | 空位候選 | 確實空位 | 實際有車 | 誤判比例 | 未知車格次數 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        *[
            f'| {row["level"]} | {row["scenes"]} | {row["predicted_empty"]} | {row["confirmed_empty"]} | '
            f'{row["false_empty"]} | {row["false_empty_pct"]:.2f}% | {row["predicted_unknown"]} |'
            for row in levels
        ],
        '',
        '![候選空位與 Blender 真值](figures/availability.png)',
        '',
        '## 同一車格的兩條路線',
        '',
        example,
        '',
        '![實際俯視融合圖上的路線比較](figures/route-example.png)',
        '',
        '## 評估口徑與原始數據',
        '',
        '- 使用 04 版的 50 張俯視圖。以 IoU ≥ 0.50 將隊友的辨識框對到固定車格，未配對或占用狀態衝突的車格標為未知。'
        f' [隊友的辨識輸出]({source})',
        '- 場景共用一張有向車道圖。驗證每條路線皆從入口出發，沿合法方向經指定入口抵達格內，'
        '再用獨立的 Bellman–Ford 最短距離判定是否最短。每個目的車格的結果會在該格被辨識為空位的場景中重複計入。',
        '- Neural A* 使用原有的合成網格權重和 CPU 離線推論。距離以 Blender 場景單位呈現，'
        '擴展節點數用來描述搜尋規模。此次沒有測量執行時間或實地行車表現。',
        '',
        '| 資料 | 內容 |',
        '| --- | --- |',
        '| [依等級統計](metrics/by-level.csv) | L1～L5 的辨識與路徑指標 |',
        '| [依場景統計](metrics/by-scene.csv) | 50 個場景的結果 |',
        '| [逐筆路徑資料](metrics/cases.csv) | 場景、車格、方法、路徑距離、擴展節點與 Blender 真值 |',
        '| [路徑節點](metrics/routes.json) | 兩種方法逐車格的節點順序 |',
        '| [評估摘要](metrics/summary.json) | 場景加權與去重車格結果、輸入雜湊與權重身分 |',
        '',
    ])
    return '\n'.join(lines)


def build(out):
    font = Path('C:/Windows/Fonts/msjh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = ['DejaVu Sans', font_manager.FontProperties(fname=font).get_name()]
    metrics = out / 'metrics'
    inputs, routes, summary = (read_json(metrics / f'{name}.json') for name in ('navigation-input', 'routes', 'summary'))
    scenes = inputs['scenes']
    levels = [{'level': level, **calculate([scene for scene in scenes if scene['level'] == level], routes)}
              for level in sorted({scene['level'] for scene in scenes})]
    write_csv(metrics / 'by-level.csv', levels)
    write_csv(metrics / 'by-scene.csv', [{'scene': scene['id'], **calculate([scene], routes)} for scene in scenes])
    overall = calculate(scenes, routes)
    example_scene = scenes[0]
    example_goal = max(
        (slot_id for slot_id, route in routes.items() if route['neural_astar']
         and example_scene['detection'][slot_id] == example_scene['ground_truth'][slot_id] == 'empty'),
        key=lambda slot_id: round(routes[slot_id]['neural_astar']['distance_world']
                                  - routes[slot_id]['astar']['distance_world'], 6),
    )
    example_slot = next(slot for slot in inputs['slots'] if slot['id'] == example_goal)
    short, neural = (routes[example_goal][method]['distance_world'] for method in METHODS)
    note = (f'{example_scene["label"]} 的 {example_goal} 經真值確認為空位。A* 路徑長 {short:.2f}，'
            f'Neural A* 路徑長 {neural:.2f}，相差 {neural-short:.2f} 場景單位。')
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    route_metrics_chart(figures / 'route-metrics.png', overall)
    availability_chart(figures / 'availability.png', levels)
    route_example(figures / 'route-example.png', inputs, example_scene, example_slot, routes[example_goal])
    (out / 'README.md').write_text(report_text(overall, levels, summary, note), encoding='utf-8')
    prepare_demo(out, inputs, routes, example_goal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BATCH)
    build(parser.parse_args().out)
