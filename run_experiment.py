#!/usr/bin/env python3
"""
完整實驗：執行 100 次模擬並產生 HTML 研究報告

Usage:
    python run_experiment.py

產出:
    report.html       - 完整研究報告
    full_matrix.npz   - 完整距離/時間矩陣 (快取)
"""
import requests
import sqlite3
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import json
import time as time_module
from datetime import datetime
from config import (DB_PATH, START_LOCATION, START_LAT, START_LNG,
                    SAMPLE_SIZE, KEEP_PERCENTAGES, OSRM_BASE_URL,
                    TARGET_LOCATIONS, MAILIAO_BBOX)

# 中文字型
matplotlib.rcParams['font.sans-serif'] = [
    'Arial Unicode MS', 'Heiti TC', 'Microsoft JhengHei',
    'Noto Sans CJK TC', 'SimHei', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False

# 油耗參數
FUEL_EFFICIENCY = 3.0    # 垃圾車油耗 km/L
DIESEL_PRICE = 32.0      # 柴油價格 TWD/L
WORK_DAYS_PER_YEAR = 312 # 每年清運天數 (6天/週)

NUM_TRIALS = 100
# 百分比情境: 保留 100%, 90%, 80%, ..., 10% 的清運地點
SCENARIOS = [int(SAMPLE_SIZE * p / 100) for p in KEEP_PERCENTAGES]
# 例: SAMPLE_SIZE=50 → [50, 45, 40, 35, 30, 25, 20, 15, 10, 5]


# ============================================================
# 資料載入
# ============================================================

def load_locations():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, name, lat, lng FROM locations')
    locations = c.fetchall()
    conn.close()
    return locations


# ============================================================
# OSRM
# ============================================================

def _osrm_table_query(coords, sources, destinations):
    """
    對 OSRM 發出一次 table 查詢。
    coords: 全部座標 (用於 URL)
    sources/destinations: 要查詢的 index 列表
    """
    coord_str = ";".join([f"{lng},{lat}" for lat, lng in coords])
    url = f"{OSRM_BASE_URL}/table/v1/driving/{coord_str}"
    params = {
        'annotations': 'duration,distance',
        'sources': ';'.join(str(i) for i in sources),
        'destinations': ';'.join(str(i) for i in destinations),
    }
    resp = requests.get(url, params=params, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    if data.get('code') != 'Ok':
        raise RuntimeError(f"OSRM 錯誤: {data.get('code')} - {data.get('message', '')}")
    return data


def build_full_matrix(coords):
    """
    分批建立完整的 NxN 時間+距離矩陣 (OSRM)。
    OSRM 免費伺服器限制 URL 長度，改用 sources/destinations 參數分批查詢。
    """
    n = len(coords)
    dur = np.zeros((n, n))
    dist = np.zeros((n, n))

    BATCH = 50  # 每批最多 50 個 sources 或 destinations
    all_indices = list(range(n))

    src_batches = [all_indices[i:i + BATCH] for i in range(0, n, BATCH)]
    dst_batches = [all_indices[i:i + BATCH] for i in range(0, n, BATCH)]
    total = len(src_batches) * len(dst_batches)
    count = 0

    for src_batch in src_batches:
        for dst_batch in dst_batches:
            count += 1
            print(f"  OSRM 批次 {count}/{total} "
                  f"({len(src_batch)} sources x {len(dst_batch)} destinations)...")
            data = _osrm_table_query(coords, src_batch, dst_batch)

            for i, si in enumerate(src_batch):
                for j, dj in enumerate(dst_batch):
                    d = data['durations'][i][j]
                    m = data['distances'][i][j]
                    dur[si][dj] = d if d is not None else 999999
                    dist[si][dj] = m if m is not None else 999999

            import time as _t
            _t.sleep(1)  # 禮貌性延遲

    print(f"  完成! 矩陣大小: ({n}, {n})")
    return dur, dist


# ============================================================
# TSP 求解
# ============================================================

def calculate_path_cost(matrix, path):
    return sum(matrix[path[i]][path[i + 1]] for i in range(len(path) - 1))


def solve_tsp_nn(matrix, start_idx=0):
    n = len(matrix)
    if n <= 1:
        return [start_idx, start_idx], 0
    visited = [False] * n
    path = [start_idx]
    visited[start_idx] = True
    current = start_idx
    for _ in range(n - 1):
        best = min((j for j in range(n) if not visited[j]),
                   key=lambda j: matrix[current][j], default=-1)
        if best == -1:
            break
        visited[best] = True
        path.append(best)
        current = best
    path.append(start_idx)
    return path, calculate_path_cost(matrix, path)


def improve_2opt(matrix, path):
    best_time = calculate_path_cost(matrix, path)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path) - 1):
                new_path = path[:i] + path[i:j + 1][::-1] + path[j + 1:]
                new_time = calculate_path_cost(matrix, new_path)
                if new_time < best_time:
                    path = new_path
                    best_time = new_time
                    improved = True
    return path, best_time


# ============================================================
# 單次模擬
# ============================================================

def run_single_trial(full_dur, full_dist, all_points, seed, detailed=False):
    """
    執行一次模擬
    detailed=True 時會回傳每一段的詳細資訊
    """
    rng = random.Random(seed)

    # 從 index 1~N 中抽 SAMPLE_SIZE 個
    sampled_indices = rng.sample(range(1, len(all_points)), SAMPLE_SIZE)
    current_indices = list(sampled_indices)

    trial_results = []

    for target in SCENARIOS:
        # 移除多餘地點
        while len(current_indices) > target:
            current_indices.remove(rng.choice(current_indices))

        # 子矩陣
        indices = [0] + list(current_indices)
        sub_dur = full_dur[np.ix_(indices, indices)]
        sub_dist = full_dist[np.ix_(indices, indices)]

        # TSP
        path, _ = solve_tsp_nn(sub_dur)
        path, total_time = improve_2opt(sub_dur, path)
        total_dist = calculate_path_cost(sub_dist, path)

        result = {
            'num_locations': target,
            'total_time_seconds': total_time,
            'total_time_minutes': total_time / 60,
            'total_distance_km': total_dist / 1000,
        }

        if detailed:
            segments = []
            for k in range(len(path) - 1):
                fi, ti = path[k], path[k + 1]
                segments.append({
                    'step': k + 1,
                    'from_name': all_points[indices[fi]][1],
                    'to_name': all_points[indices[ti]][1],
                    'time_seconds': sub_dur[fi][ti],
                    'time_minutes': sub_dur[fi][ti] / 60,
                    'distance_km': sub_dist[fi][ti] / 1000,
                    'cumulative_time_min': sum(sub_dur[path[m]][path[m + 1]]
                                               for m in range(k + 1)) / 60,
                })
            result['segments'] = segments
            result['location_names'] = [all_points[idx][1] for idx in indices[1:]]

        trial_results.append(result)

    return trial_results


# ============================================================
# 圖表產生 (base64)
# ============================================================

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return b64


def make_first_trial_charts(first_trial):
    """產生第一次模擬的長條圖和折線圖"""
    nums = [r['num_locations'] for r in first_trial]
    times = [r['total_time_minutes'] for r in first_trial]
    dists = [r['total_distance_km'] for r in first_trial]

    cmap = plt.colormaps.get_cmap('RdYlGn').resampled(len(nums))
    colors = [cmap(i) for i in range(len(nums))]

    # --- 時間長條圖 ---
    fig1, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(nums)), times, color=colors, edgecolor='white', linewidth=1.5)
    ax.set_xticks(range(len(nums)))
    pct_labels = [f'{p}%\n({n}個)' for p, n in zip(KEEP_PERCENTAGES, nums)]
    ax.set_xticklabels(pct_labels, fontsize=9)
    ax.set_ylabel('總行程時間 (分鐘)', fontsize=12)
    ax.set_title('第一次模擬：不同清運地點數量的行程時間', fontsize=13, fontweight='bold')
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{t:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    bar_b64 = fig_to_base64(fig1)

    # --- 折線圖 (時間+距離雙軸) ---
    fig2, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(KEEP_PERCENTAGES, times, 'o-', color='#e74c3c', linewidth=2.5, markersize=10,
             markerfacecolor='#e74c3c', markeredgecolor='white', markeredgewidth=2, label='行程時間')
    ax1.set_xlabel('保留清運地點百分比 (%)', fontsize=12)
    ax1.set_ylabel('總行程時間 (分鐘)', fontsize=12, color='#e74c3c')
    ax1.set_xticks(KEEP_PERCENTAGES)
    ax1.invert_xaxis()  # 100% 在左, 10% 在右
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(KEEP_PERCENTAGES, dists, 's--', color='#3498db', linewidth=2, markersize=8,
             markerfacecolor='#3498db', markeredgecolor='white', markeredgewidth=2, label='行駛距離')
    ax2.set_ylabel('總行駛距離 (km)', fontsize=12, color='#3498db')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    fig2.suptitle('保留比例與行程時間/距離關係', fontsize=13, fontweight='bold')
    line_b64 = fig_to_base64(fig2)

    return bar_b64, line_b64


def make_segment_chart(segments, num_locations):
    """產生各段行駛時間的長條圖"""
    steps = [s['step'] for s in segments]
    seg_times = [s['time_minutes'] for s in segments]

    fig, ax = plt.subplots(figsize=(max(8, len(steps) * 0.3), 4))
    ax.bar(steps, seg_times, color='#3498db', edgecolor='white', linewidth=0.5)
    ax.set_xlabel('路段編號', fontsize=10)
    ax.set_ylabel('行駛時間 (分鐘)', fontsize=10)
    ax.set_title(f'{num_locations} 個地點 - 各路段行駛時間', fontsize=11, fontweight='bold')

    # 只顯示部分刻度避免擁擠
    if len(steps) > 20:
        tick_step = max(1, len(steps) // 15)
        ax.set_xticks(steps[::tick_step])

    b64 = fig_to_base64(fig)
    return b64


def make_100trials_charts(all_trials):
    """產生 100 次模擬的統計圖"""
    # 整理數據
    scenario_times = {s: [] for s in SCENARIOS}
    scenario_dists = {s: [] for s in SCENARIOS}

    for trial in all_trials:
        for r in trial:
            scenario_times[r['num_locations']].append(r['total_time_minutes'])
            scenario_dists[r['num_locations']].append(r['total_distance_km'])

    means = [np.mean(scenario_times[s]) for s in SCENARIOS]
    stds = [np.std(scenario_times[s]) for s in SCENARIOS]
    dist_means = [np.mean(scenario_dists[s]) for s in SCENARIOS]
    dist_stds = [np.std(scenario_dists[s]) for s in SCENARIOS]

    cmap = plt.colormaps.get_cmap('RdYlGn').resampled(len(SCENARIOS))
    colors = [cmap(i) for i in range(len(SCENARIOS))]

    # --- 平均時間 + 誤差棒 ---
    fig1, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(SCENARIOS)), means, yerr=stds, capsize=5,
                  color=colors, edgecolor='white', linewidth=1.5,
                  error_kw={'linewidth': 2, 'color': '#333'})
    ax.set_xticks(range(len(SCENARIOS)))
    pct_labels = [f'{p}%\n({n}個)' for p, n in zip(KEEP_PERCENTAGES, SCENARIOS)]
    ax.set_xticklabels(pct_labels, fontsize=9)
    ax.set_ylabel('平均行程時間 (分鐘)', fontsize=12)
    ax.set_title(f'{NUM_TRIALS} 次模擬：平均行程時間與標準差', fontsize=13, fontweight='bold')
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 1, f'{m:.1f}±{s:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    stats_bar_b64 = fig_to_base64(fig1)

    # --- 箱形圖 ---
    fig2, ax = plt.subplots(figsize=(10, 5))
    box_data = [scenario_times[s] for s in SCENARIOS]
    box_labels = [f'{p}%' for p in KEEP_PERCENTAGES]
    bp = ax.boxplot(box_data, tick_labels=box_labels,
                    patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('行程時間 (分鐘)', fontsize=12)
    ax.set_xlabel('保留清運地點百分比', fontsize=12)
    ax.set_title(f'{NUM_TRIALS} 次模擬：行程時間分佈', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    boxplot_b64 = fig_to_base64(fig2)

    # --- 節省比例折線圖 ---
    baseline = means[0]  # 50 個地點 = 基準
    savings_pct = [(baseline - m) / baseline * 100 for m in means]

    fig3, ax = plt.subplots(figsize=(10, 5))
    ax.plot(KEEP_PERCENTAGES, savings_pct, 'o-', color='#27ae60', linewidth=2.5, markersize=10,
            markerfacecolor='#27ae60', markeredgecolor='white', markeredgewidth=2)
    ax.set_xlabel('保留清運地點百分比 (%)', fontsize=12)
    ax.set_ylabel('節省時間百分比 (%)', fontsize=12)
    ax.set_title(f'相較全部清運 ({SAMPLE_SIZE}個地點) 的時間節省比例', fontsize=13, fontweight='bold')
    ax.set_xticks(KEEP_PERCENTAGES)
    ax.invert_xaxis()  # 100% 在左, 10% 在右
    ax.grid(True, alpha=0.3)
    for pct, s in zip(KEEP_PERCENTAGES, savings_pct):
        ax.annotate(f'{s:.1f}%', (pct, s), textcoords="offset points",
                    xytext=(0, 12), ha='center', fontsize=10, fontweight='bold')
    savings_b64 = fig_to_base64(fig3)

    return (stats_bar_b64, boxplot_b64, savings_b64,
            means, stds, dist_means, dist_stds, scenario_times)


# ============================================================
# HTML 報告產生
# ============================================================

def generate_html_report(first_trial, all_trials, all_points):
    """產生完整 HTML 研究報告"""

    # 第一次模擬的圖表
    bar_b64, line_b64 = make_first_trial_charts(first_trial)

    # 各段路徑圖表
    segment_charts = {}
    for r in first_trial:
        if 'segments' in r:
            segment_charts[r['num_locations']] = make_segment_chart(
                r['segments'], r['num_locations'])

    # 100 次模擬統計
    (stats_bar_b64, boxplot_b64, savings_b64,
     means, stds, dist_means, dist_stds, scenario_times) = make_100trials_charts(all_trials)

    # 節省計算
    base_time = means[0]
    base_dist = dist_means[0]

    savings_table_rows = ""
    for i, (s, keep_pct) in enumerate(zip(SCENARIOS, KEEP_PERCENTAGES)):
        saved_time = base_time - means[i]
        saved_dist = base_dist - dist_means[i]
        saved_fuel = saved_dist / FUEL_EFFICIENCY
        saved_cost_daily = saved_fuel * DIESEL_PRICE
        saved_cost_yearly = saved_cost_daily * WORK_DAYS_PER_YEAR
        time_pct = (saved_time / base_time * 100) if base_time > 0 else 0
        skipped = SAMPLE_SIZE - s

        savings_table_rows += f"""
        <tr>
            <td>{keep_pct}% ({s}個)</td>
            <td>{100 - keep_pct}% ({skipped}個)</td>
            <td>{means[i]:.1f} ± {stds[i]:.1f}</td>
            <td>{dist_means[i]:.1f} ± {dist_stds[i]:.1f}</td>
            <td>{saved_time:.1f} ({time_pct:.1f}%)</td>
            <td>{saved_dist:.1f}</td>
            <td>{saved_fuel:.1f}</td>
            <td>NT$ {saved_cost_daily:.0f}</td>
            <td>NT$ {saved_cost_yearly:,.0f}</td>
        </tr>"""

    # 第一次模擬詳細路段表格
    detail_sections = ""
    for r, keep_pct in zip(first_trial, KEEP_PERCENTAGES):
        n = r['num_locations']
        skipped = SAMPLE_SIZE - n

        # 路段表
        seg_rows = ""
        if 'segments' in r:
            for seg in r['segments']:
                seg_rows += f"""
                <tr>
                    <td>{seg['step']}</td>
                    <td>{seg['from_name']}</td>
                    <td>{seg['to_name']}</td>
                    <td>{seg['time_minutes']:.1f}</td>
                    <td>{seg['distance_km']:.2f}</td>
                    <td>{seg['cumulative_time_min']:.1f}</td>
                </tr>"""

        chart_img = ""
        if n in segment_charts:
            chart_img = f'<img src="data:image/png;base64,{segment_charts[n]}" style="max-width:100%;">'

        detail_sections += f"""
        <div class="scenario-detail">
            <h4>情境：保留 {keep_pct}% — 清運 {n} 個地點（略過 {skipped} 個, {100-keep_pct}%）</h4>
            <div class="summary-box">
                <span>總時間: <strong>{r['total_time_minutes']:.1f} 分鐘</strong></span>
                <span>總距離: <strong>{r['total_distance_km']:.1f} km</strong></span>
                <span>預估油耗: <strong>{r['total_distance_km']/FUEL_EFFICIENCY:.1f} L</strong></span>
            </div>
            {chart_img}
            <details>
                <summary>展開各路段明細 ({len(r.get('segments', []))} 段)</summary>
                <table class="segment-table">
                    <thead>
                        <tr>
                            <th>路段</th>
                            <th>起點</th>
                            <th>終點</th>
                            <th>時間 (分鐘)</th>
                            <th>距離 (km)</th>
                            <th>累計時間 (分鐘)</th>
                        </tr>
                    </thead>
                    <tbody>{seg_rows}</tbody>
                </table>
            </details>
        </div>
        """

    # 100 次統計表
    stats_rows = ""
    for i, (s, keep_pct) in enumerate(zip(SCENARIOS, KEEP_PERCENTAGES)):
        times_arr = scenario_times[s]
        stats_rows += f"""
        <tr>
            <td>{keep_pct}% ({s}個)</td>
            <td>{means[i]:.1f}</td>
            <td>{stds[i]:.1f}</td>
            <td>{min(times_arr):.1f}</td>
            <td>{max(times_arr):.1f}</td>
            <td>{np.median(times_arr):.1f}</td>
        </tr>"""

    today = datetime.now().strftime('%Y 年 %m 月 %d 日')

    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>智慧回收筒感測器對垃圾清運路徑效率之影響研究</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Noto Sans TC', 'Microsoft JhengHei', sans-serif;
            line-height: 1.8;
            color: #2c3e50;
            background: #f8f9fa;
        }}
        .container {{
            max-width: 960px;
            margin: 0 auto;
            padding: 20px;
        }}
        header {{
            background: linear-gradient(135deg, #2c3e50, #3498db);
            color: white;
            padding: 40px 20px;
            text-align: center;
            border-radius: 0 0 12px 12px;
        }}
        header h1 {{
            font-size: 1.8em;
            margin-bottom: 8px;
        }}
        header p {{
            opacity: 0.9;
            font-size: 1.05em;
        }}
        section {{
            background: white;
            margin: 24px 0;
            padding: 28px 32px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}
        h2 {{
            color: #2c3e50;
            border-left: 4px solid #3498db;
            padding-left: 12px;
            margin-bottom: 16px;
            font-size: 1.35em;
        }}
        h3 {{
            color: #34495e;
            margin: 20px 0 10px;
            font-size: 1.15em;
        }}
        h4 {{
            color: #2c3e50;
            margin: 16px 0 8px;
            font-size: 1.05em;
            border-bottom: 2px solid #ecf0f1;
            padding-bottom: 6px;
        }}
        p {{ margin-bottom: 12px; }}
        ul {{ margin: 8px 0 12px 24px; }}
        li {{ margin-bottom: 4px; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 12px 0;
            font-size: 0.92em;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 8px 10px;
            text-align: center;
        }}
        th {{
            background: #34495e;
            color: white;
            font-weight: 600;
        }}
        tr:nth-child(even) {{ background: #f8f9fa; }}
        tr:hover {{ background: #edf2f7; }}
        .chart-container {{
            text-align: center;
            margin: 16px 0;
        }}
        .chart-container img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        }}
        .chart-row {{
            display: flex;
            gap: 16px;
            flex-wrap: wrap;
            justify-content: center;
        }}
        .chart-row .chart-container {{
            flex: 1;
            min-width: 300px;
        }}
        .summary-box {{
            display: flex;
            gap: 24px;
            flex-wrap: wrap;
            background: #ecf0f1;
            padding: 12px 16px;
            border-radius: 6px;
            margin: 8px 0 12px;
        }}
        .summary-box span {{ font-size: 0.95em; }}
        .highlight {{
            background: #fff3cd;
            border-left: 4px solid #f1c40f;
            padding: 12px 16px;
            margin: 16px 0;
            border-radius: 0 6px 6px 0;
        }}
        .conclusion-box {{
            background: linear-gradient(135deg, #e8f8f5, #d5f5e3);
            border-left: 4px solid #27ae60;
            padding: 16px 20px;
            margin: 16px 0;
            border-radius: 0 8px 8px 0;
        }}
        .scenario-detail {{
            border: 1px solid #ecf0f1;
            padding: 16px;
            margin: 12px 0;
            border-radius: 8px;
        }}
        .segment-table {{
            font-size: 0.85em;
            max-height: 400px;
            display: block;
            overflow-y: auto;
        }}
        .segment-table thead {{ position: sticky; top: 0; }}
        details {{ margin: 8px 0; }}
        summary {{
            cursor: pointer;
            color: #3498db;
            font-weight: 600;
            padding: 4px 0;
        }}
        .param-table td:first-child {{ text-align: left; font-weight: 600; }}
        .param-table td:last-child {{ text-align: left; }}
        footer {{
            text-align: center;
            padding: 24px;
            color: #999;
            font-size: 0.85em;
        }}
    </style>
</head>
<body>

<header>
    <h1>智慧回收筒感測器對垃圾清運路徑效率之影響研究</h1>
    <p>以雲林縣麥寮鄉為例之模擬實驗</p>
    <p style="margin-top: 8px; font-size: 0.9em;">{today}</p>
</header>

<div class="container">

<!-- ==================== 壹、研究目的 ==================== -->
<section>
    <h2>壹、研究目的</h2>
    <p>
        傳統垃圾清運車每日必須按照固定路線，逐一停靠所有回收點進行清運作業，
        無論該回收筒是否已滿。這種方式導致了不必要的行駛距離與時間浪費，
        也增加了燃料消耗與碳排放。
    </p>
    <p>
        近年來，物聯網 (IoT) 技術的發展使得<strong>智慧回收筒感測器</strong>成為可能。
        透過在回收筒中安裝容量感測器，清運車可即時得知各回收筒的填充狀態，
        從而<strong>略過尚未達到清運標準的回收點</strong>，僅清運真正需要處理的地點。
    </p>
    <p>本研究旨在探討以下問題：</p>
    <ul>
        <li>在導入智慧感測器後，若能略過不同比例的回收點，可以<strong>節省多少清運時間</strong>？</li>
        <li>時間節省能轉化為多少<strong>油料成本</strong>的降低？</li>
        <li>略過的回收點數量與節省效益之間，是否存在<strong>非線性</strong>關係？</li>
    </ul>

    <div class="highlight">
        <strong>研究場域：</strong>雲林縣麥寮鄉（面積約 80 km²），涵蓋 {TARGET_LOCATIONS} 個真實回收點位（資料來源：OpenStreetMap）。
    </div>
</section>

<!-- ==================== 貳、研究方法 ==================== -->
<section>
    <h2>貳、研究方法</h2>

    <h3>2.1 地點資料蒐集</h3>
    <p>
        透過 <strong>OpenStreetMap Overpass API</strong> 取得雲林縣麥寮鄉範圍內
        （經緯度 {MAILIAO_BBOX[0]}°N ~ {MAILIAO_BBOX[2]}°N, {MAILIAO_BBOX[1]}°E ~ {MAILIAO_BBOX[3]}°E）
        的公共設施位置，包含便利商店、學校、廟宇、加油站、公園、社區活動中心等，
        共取得 <strong>{TARGET_LOCATIONS} 個地點</strong>作為模擬回收點。
    </p>

    <h3>2.2 行車時間矩陣</h3>
    <p>
        使用 <strong>OSRM (Open Source Routing Machine)</strong> 路徑引擎，
        計算所有地點間的兩兩行車時間與距離。OSRM 以 OpenStreetMap 道路網路資料為基礎，
        提供符合真實路況的行車時間估算。
        本研究一次建立完整的 101×101 矩陣（100 個回收點 + 1 個起點），
        後續模擬僅需擷取子矩陣，無需重複查詢。
    </p>

    <h3>2.3 路徑最佳化</h3>
    <p>
        清運路徑規劃本質上是<strong>旅行推銷員問題 (Traveling Salesman Problem, TSP)</strong>。
        本研究採用兩階段求解策略：
    </p>
    <ul>
        <li><strong>第一階段：最近鄰居法 (Nearest Neighbor)</strong> — 從起點出發，每次選擇最近的未訪問地點，快速產生可行解。</li>
        <li><strong>第二階段：2-opt 局部搜尋</strong> — 反覆嘗試交換路徑中的兩個邊，若能縮短總距離則採用，直到無法再改善為止。</li>
    </ul>

    <h3>2.4 模擬設計</h3>
    <p>每次模擬的流程如下：</p>
    <ol>
        <li>從 {TARGET_LOCATIONS} 個回收點中<strong>隨機抽取 {SAMPLE_SIZE} 個</strong>作為當日需要清運的範圍。</li>
        <li>模擬<strong>全部清運</strong>（{SAMPLE_SIZE} 個地點, 100%），計算最佳路徑的總時間與距離。</li>
        <li>模擬感測器回報後，依序保留 90%、80%、…、10% 的地點，重新計算路徑。</li>
        <li>共產生 {len(SCENARIOS)} 種情境（100% ~ 10%），比較各情境的行程時間與距離。</li>
    </ol>
    <p>
        為確保統計可信度，上述流程<strong>重複 {NUM_TRIALS} 次</strong>（每次使用不同的隨機種子），
        最後取平均值與標準差。
    </p>

    <h3>2.5 成本估算參數</h3>
    <table class="param-table">
        <tr><th>參數</th><th>數值</th></tr>
        <tr><td>垃圾車平均油耗</td><td>{FUEL_EFFICIENCY} km/L（柴油）</td></tr>
        <tr><td>柴油價格</td><td>NT$ {DIESEL_PRICE:.0f}/L</td></tr>
        <tr><td>每年清運天數</td><td>{WORK_DAYS_PER_YEAR} 天（每週 6 天）</td></tr>
        <tr><td>起點/終點</td><td>{START_LOCATION}（{START_LAT}, {START_LNG}）</td></tr>
        <tr><td>路徑引擎</td><td>OSRM (Open Source Routing Machine)</td></tr>
        <tr><td>地圖資料</td><td>OpenStreetMap</td></tr>
    </table>
</section>

<!-- ==================== 參、第一次模擬結果 ==================== -->
<section>
    <h2>參、第一次模擬結果（詳細）</h2>
    <p>
        以下為第一次模擬（seed = 1）的詳細結果，包含各情境的完整路線及每一路段的行駛時間。
    </p>

    <div class="chart-row">
        <div class="chart-container">
            <img src="data:image/png;base64,{bar_b64}" alt="長條圖">
        </div>
        <div class="chart-container">
            <img src="data:image/png;base64,{line_b64}" alt="折線圖">
        </div>
    </div>

    {detail_sections}
</section>

<!-- ==================== 肆、100 次模擬統計 ==================== -->
<section>
    <h2>肆、{NUM_TRIALS} 次模擬統計結果</h2>
    <p>
        為消除單次模擬的隨機偏差，本研究以不同的隨機種子重複執行 {NUM_TRIALS} 次模擬。
        以下為各情境的統計數據。
    </p>

    <h3>4.1 行程時間統計</h3>
    <table>
        <thead>
            <tr>
                <th>保留比例 (地點數)</th>
                <th>平均時間 (分鐘)</th>
                <th>標準差 (分鐘)</th>
                <th>最小值</th>
                <th>最大值</th>
                <th>中位數</th>
            </tr>
        </thead>
        <tbody>{stats_rows}</tbody>
    </table>

    <div class="chart-row">
        <div class="chart-container">
            <img src="data:image/png;base64,{stats_bar_b64}" alt="平均時間長條圖">
        </div>
        <div class="chart-container">
            <img src="data:image/png;base64,{boxplot_b64}" alt="箱形圖">
        </div>
    </div>

    <h3>4.2 節省效益分析</h3>
    <div class="chart-container">
        <img src="data:image/png;base64,{savings_b64}" alt="節省比例圖" style="max-width: 600px;">
    </div>

    <table>
        <thead>
            <tr>
                <th>保留比例 (地點數)</th>
                <th>略過比例 (地點數)</th>
                <th>平均時間 (分鐘)</th>
                <th>平均距離 (km)</th>
                <th>節省時間 (分鐘)</th>
                <th>節省距離 (km)</th>
                <th>節省油量 (L)</th>
                <th>每日節省</th>
                <th>每年節省</th>
            </tr>
        </thead>
        <tbody>{savings_table_rows}</tbody>
    </table>
</section>

<!-- ==================== 伍、結論 ==================== -->
<section>
    <h2>伍、結論</h2>
    <div class="conclusion-box">
        <p>本研究透過 {NUM_TRIALS} 次蒙地卡羅模擬，以雲林縣麥寮鄉為場域，分析智慧回收筒感測器的導入效益。主要發現如下：</p>
        <ul>
            <li>若感測器能使清運車<strong>略過 10%</strong>的回收點（保留 90%, {SCENARIOS[1]} 個），
                平均可節省 <strong>{base_time - means[1]:.1f} 分鐘</strong>
                （約 {(base_time - means[1]) / base_time * 100:.1f}%）的行程時間。</li>
            <li>若能略過 <strong>50%</strong>的回收點（保留 50%, {SCENARIOS[5]} 個），
                平均可節省 <strong>{base_time - means[5]:.1f} 分鐘</strong>
                （約 {(base_time - means[5]) / base_time * 100:.1f}%），
                每年約可節省 <strong>NT$ {(base_dist - dist_means[5]) / FUEL_EFFICIENCY * DIESEL_PRICE * WORK_DAYS_PER_YEAR:,.0f}</strong> 油料費用。</li>
            <li>從折線圖可觀察到，略過地點數量與節省時間之間呈<strong>近似線性但略有遞減</strong>趨勢，
                顯示前幾個被略過的地點所帶來的邊際效益較大。</li>
        </ul>
        <p style="margin-top: 12px;">
            綜合以上結果，導入智慧回收筒感測器確實能有效減少不必要的清運路程，
            不僅節省時間與油料成本，亦有助於降低碳排放，具有推廣至其他鄉鎮的潛力。
        </p>
    </div>
</section>

</div>

<footer>
    本研究使用 OpenStreetMap 地圖資料與 OSRM 開源路徑引擎，模擬實驗以 Python 實作。<br>
    產生時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
</footer>

</body>
</html>"""

    return html


# ============================================================
# 主程式
# ============================================================

def main():
    start_time = time_module.time()
    print("=" * 60)
    print("  智慧回收筒感測器路徑效率研究 - 完整實驗")
    print("=" * 60)

    # 載入地點
    all_locations = load_locations()
    print(f"\n資料庫: {len(all_locations)} 個地點")
    if len(all_locations) < SAMPLE_SIZE:
        print("地點不足，請先執行 fetch_locations.py")
        return

    # 建立完整座標列表: index 0 = 起點
    start_point = (0, START_LOCATION, START_LAT, START_LNG)
    all_points = [start_point] + list(all_locations)
    coords = [(p[2], p[3]) for p in all_points]

    # 建立完整距離矩陣 (OSRM, 一次性)
    matrix_file = 'full_matrix.npz'
    print(f"\n建立 {len(coords)}x{len(coords)} 完整距離矩陣...")
    try:
        cached = np.load(matrix_file)
        full_dur = cached['duration']
        full_dist = cached['distance']
        if full_dur.shape[0] == len(coords):
            print(f"  使用快取: {matrix_file}")
        else:
            raise ValueError("矩陣大小不符")
    except Exception:
        full_dur, full_dist = build_full_matrix(coords)
        np.savez(matrix_file, duration=full_dur, distance=full_dist)
        print(f"  已儲存至 {matrix_file}")

    # 第 1 次模擬 (詳細)
    print(f"\n[Trial  1/{NUM_TRIALS}] 執行詳細模擬...")
    first_trial = run_single_trial(full_dur, full_dist, all_points, seed=1, detailed=True)
    for r in first_trial:
        print(f"  {r['num_locations']:2d} 個地點: "
              f"{r['total_time_minutes']:.1f} min, {r['total_distance_km']:.1f} km")

    # 第 2~100 次模擬
    print(f"\n[Trial 2~{NUM_TRIALS}] 執行批次模擬...")
    all_trials = [first_trial]
    for trial_num in range(2, NUM_TRIALS + 1):
        result = run_single_trial(full_dur, full_dist, all_points, seed=trial_num, detailed=False)
        all_trials.append(result)
        if trial_num % 20 == 0:
            print(f"  已完成 {trial_num}/{NUM_TRIALS} 次")

    # 產生 HTML 報告
    print(f"\n產生 HTML 報告...")
    html = generate_html_report(first_trial, all_trials, all_points)

    report_file = 'report.html'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(html)

    elapsed = time_module.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  完成! 耗時 {elapsed:.1f} 秒")
    print(f"  報告: {report_file}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
