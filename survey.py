"""
Step 3-9: 路徑規劃研究
- 從 100 個地點中抽樣 50 個
- 逐步移除 10 個地點 (50 -> 40 -> 30 -> 20 -> 10)
- 使用 OSRM (免費) 計算各情境的最佳走訪路徑時間
- 以圖表比較結果
"""
import requests
import sqlite3
import random
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import json
import time
from datetime import datetime
from config import (DB_PATH, START_LOCATION, START_LAT, START_LNG,
                    SAMPLE_SIZE, KEEP_PERCENTAGES, OSRM_BASE_URL)

# 支援中文字型
matplotlib.rcParams['font.sans-serif'] = [
    'Arial Unicode MS', 'Heiti TC', 'Microsoft JhengHei',
    'Noto Sans CJK TC', 'SimHei', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False


# ============================================================
# 資料庫操作
# ============================================================

def load_locations():
    """從資料庫載入所有地點"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, name, lat, lng FROM locations')
    locations = c.fetchall()
    conn.close()
    return locations


# ============================================================
# OSRM 免費路徑引擎
# ============================================================

def build_time_matrix_osrm(coords):
    """
    使用 OSRM Table API 建立 N×N 行車時間矩陣 (免費)
    coords: [(lat, lng), ...]
    回傳: numpy array，單位為秒
    """
    n = len(coords)

    # OSRM 格式: lng,lat (注意順序與一般相反)
    coord_str = ";".join([f"{lng},{lat}" for lat, lng in coords])

    url = f"{OSRM_BASE_URL}/table/v1/driving/{coord_str}"
    params = {'annotations': 'duration'}

    print(f"  OSRM Table API: {n} 個點 ({n}x{n} = {n*n} 個元素)...")

    resp = requests.get(url, params=params, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    if data.get('code') != 'Ok':
        raise RuntimeError(f"OSRM 錯誤: {data.get('code')} - {data.get('message', '')}")

    matrix = np.array(data['durations'])

    # 檢查是否有 None (無法到達的路徑)
    matrix = np.where(matrix == None, 999999, matrix).astype(float)

    print(f"  完成! 矩陣大小: {matrix.shape}")
    return matrix


# ============================================================
# TSP 求解器 (Nearest Neighbor + 2-opt 改善)
# ============================================================

def calculate_path_time(matrix, path):
    """計算路徑總時間"""
    total = 0
    for i in range(len(path) - 1):
        total += matrix[path[i]][path[i + 1]]
    return total


def solve_tsp_nearest_neighbor(matrix, start_idx=0):
    """最近鄰居法求解 TSP"""
    n = len(matrix)
    if n <= 1:
        return [start_idx, start_idx], 0

    visited = [False] * n
    path = [start_idx]
    visited[start_idx] = True
    current = start_idx

    for _ in range(n - 1):
        best_next = -1
        best_time = float('inf')
        for j in range(n):
            if not visited[j] and matrix[current][j] < best_time:
                best_time = matrix[current][j]
                best_next = j

        if best_next == -1:
            break

        visited[best_next] = True
        path.append(best_next)
        current = best_next

    # 回到起點
    path.append(start_idx)
    total_time = calculate_path_time(matrix, path)
    return path, total_time


def improve_2opt(matrix, path):
    """2-opt 局部搜尋改善路徑"""
    best_time = calculate_path_time(matrix, path)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path) - 1):
                new_path = path[:i] + path[i:j + 1][::-1] + path[j + 1:]
                new_time = calculate_path_time(matrix, new_path)
                if new_time < best_time:
                    path = new_path
                    best_time = new_time
                    improved = True

    return path, best_time


# ============================================================
# 主要研究流程
# ============================================================

def run_survey(seed=42):
    """執行路徑規劃研究"""
    random.seed(seed)
    np.random.seed(seed)

    # 載入地點
    all_locations = load_locations()
    print(f"資料庫共 {len(all_locations)} 個地點")

    if len(all_locations) < SAMPLE_SIZE:
        print(f"地點不足 {SAMPLE_SIZE} 個，請先執行 fetch_locations.py")
        return

    # 起點
    start_point = (0, START_LOCATION, START_LAT, START_LNG)
    print(f"起點/終點: {START_LOCATION} ({START_LAT}, {START_LNG})")

    # 隨機抽取 50 個地點
    sampled = random.sample(all_locations, SAMPLE_SIZE)
    print(f"\n已從 {len(all_locations)} 個地點中隨機抽取 {SAMPLE_SIZE} 個:")
    for i, loc in enumerate(sampled[:5]):
        print(f"  {i + 1}. {loc[1]}")
    print(f"  ... (共 {len(sampled)} 個)")

    # 建立座標列表: index 0 = 起點, index 1~50 = 抽樣地點
    all_points = [start_point] + list(sampled)
    coords = [(p[2], p[3]) for p in all_points]

    # 建立距離矩陣 (OSRM，一次完成)
    matrix_file = 'time_matrix.npy'
    print(f"\n建立 {len(coords)}x{len(coords)} 行車時間矩陣 (OSRM)...")
    time_matrix = build_time_matrix_osrm(coords)
    np.save(matrix_file, time_matrix)
    print(f"矩陣已儲存至 {matrix_file}")

    # 儲存抽樣地點對照表
    points_file = 'sampled_points.json'
    points_info = [{'index': i, 'name': p[1], 'lat': p[2], 'lng': p[3]}
                   for i, p in enumerate(all_points)]
    with open(points_file, 'w', encoding='utf-8') as f:
        json.dump(points_info, f, ensure_ascii=False, indent=2)

    # 執行各情境
    current_indices = list(range(1, len(all_points)))  # index 1~50
    waypoint_counts = [int(SAMPLE_SIZE * p / 100) for p in KEEP_PERCENTAGES]  # 百分比情境

    results = []

    for target_count in waypoint_counts:
        # 隨機移除地點至目標數量
        while len(current_indices) > target_count:
            removed = random.choice(current_indices)
            current_indices.remove(removed)
            removed_name = all_points[removed][1]

        # 擷取子矩陣 (起點 + 當前地點)
        indices = [0] + list(current_indices)
        sub_matrix = time_matrix[np.ix_(indices, indices)]

        # 求解 TSP
        path, _ = solve_tsp_nearest_neighbor(sub_matrix, start_idx=0)
        path, total_time = improve_2opt(sub_matrix, path)

        total_minutes = total_time / 60
        total_hours = total_time / 3600

        # 取得路徑中的地點名稱
        path_names = [all_points[indices[p]][1] for p in path]

        print(f"\n{'=' * 60}")
        print(f"  {target_count} 個地點")
        print(f"  總行程時間: {total_minutes:.1f} 分鐘 ({total_hours:.2f} 小時)")
        print(f"  路徑:")
        print(f"    {path_names[0]} (起點)")
        for k in range(1, min(4, len(path_names) - 1)):
            print(f"    -> {path_names[k]}")
        if len(path_names) > 5:
            print(f"    -> ... (共 {len(path_names) - 2} 站)")
        print(f"    -> {path_names[-1]} (回到起點)")
        print(f"{'=' * 60}")

        results.append({
            'num_locations': target_count,
            'total_time_seconds': round(total_time, 1),
            'total_time_minutes': round(total_minutes, 1),
            'total_time_hours': round(total_hours, 2),
            'path_names': path_names,
            'location_names': [all_points[indices[i]][1] for i in range(1, len(indices))]
        })

    # 儲存結果
    results_file = 'survey_results.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'start_location': START_LOCATION,
            'seed': seed,
            'method': 'OSRM + Nearest Neighbor + 2-opt',
            'scenarios': results
        }, f, ensure_ascii=False, indent=2)
    print(f"\n結果已儲存至 {results_file}")

    # 產生圖表
    visualize(results)

    return results


# ============================================================
# 視覺化
# ============================================================

def visualize(results):
    """產生比較圖表"""
    nums = [r['num_locations'] for r in results]
    times_min = [r['total_time_minutes'] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- 長條圖 ---
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db']
    bars = axes[0].bar(range(len(nums)), times_min, color=colors,
                       edgecolor='white', linewidth=1.5)
    axes[0].set_xticks(range(len(nums)))
    axes[0].set_xticklabels([f'{n} 個地點' for n in nums], fontsize=12)
    axes[0].set_ylabel('總行程時間 (分鐘)', fontsize=12)
    axes[0].set_title('不同地點數量的最佳路徑行程時間', fontsize=14, fontweight='bold')

    for bar, t in zip(bars, times_min):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'{t:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # --- 折線圖 ---
    axes[1].plot(nums, times_min, 'o-', color='#2c3e50', linewidth=2.5, markersize=10,
                 markerfacecolor='#e74c3c', markeredgecolor='white', markeredgewidth=2)
    axes[1].set_xlabel('地點數量', fontsize=12)
    axes[1].set_ylabel('總行程時間 (分鐘)', fontsize=12)
    axes[1].set_title('地點數量與行程時間關係', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(nums)

    for n, t in zip(nums, times_min):
        axes[1].annotate(f'{t:.1f}', (n, t), textcoords="offset points",
                         xytext=(0, 12), ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()

    chart_file = 'survey_results.png'
    plt.savefig(chart_file, dpi=150, bbox_inches='tight')
    print(f"圖表已儲存為 {chart_file}")
    plt.show()


if __name__ == '__main__':
    run_survey()
