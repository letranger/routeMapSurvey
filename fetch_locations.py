"""
Step 1-2: 從 OpenStreetMap 取得雲林縣麥寮鄉地點，存入 SQLite 資料庫
使用 Overpass API (完全免費，不需 API key)
"""
import requests
import sqlite3
import time
import random
import math
from config import DB_PATH, MAILIAO_BBOX, MAILIAO_CENTER, TARGET_LOCATIONS

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def create_db():
    """建立 SQLite 資料庫及 locations 資料表"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS locations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        osm_id TEXT UNIQUE,
        name TEXT NOT NULL,
        lat REAL NOT NULL,
        lng REAL NOT NULL,
        place_type TEXT,
        address TEXT
    )''')
    conn.commit()
    return conn


def fetch_from_overpass():
    """使用 Overpass API 從 OpenStreetMap 取得麥寮鄉的地點"""
    south, west, north, east = MAILIAO_BBOX

    # 搜尋各種 POI 類型
    queries = [
        # amenity: 餐廳、便利商店、學校、醫院、銀行、加油站...
        f'''[out:json][timeout:30];
        (
          node["amenity"~"restaurant|fast_food|cafe|convenience|fuel|bank|pharmacy|hospital|clinic|school|kindergarten|place_of_worship|post_office|police|fire_station|library|community_centre"]({south},{west},{north},{east});
          way["amenity"~"restaurant|fast_food|cafe|convenience|fuel|bank|pharmacy|hospital|clinic|school|kindergarten|place_of_worship|post_office|police|fire_station|library|community_centre"]({south},{west},{north},{east});
        );
        out center;''',

        # shop: 商店、超市、五金行...
        f'''[out:json][timeout:30];
        (
          node["shop"]({south},{west},{north},{east});
          way["shop"]({south},{west},{north},{east});
        );
        out center;''',

        # office, tourism, leisure
        f'''[out:json][timeout:30];
        (
          node["office"]({south},{west},{north},{east});
          node["tourism"]({south},{west},{north},{east});
          node["leisure"~"park|playground|sports_centre"]({south},{west},{north},{east});
          way["leisure"~"park|playground|sports_centre"]({south},{west},{north},{east});
        );
        out center;''',
    ]

    all_places = {}

    for i, query in enumerate(queries):
        print(f"  Overpass 查詢 {i + 1}/{len(queries)}...")
        try:
            resp = requests.post(OVERPASS_URL, data={'data': query}, timeout=60)
            resp.raise_for_status()
            data = resp.json()

            for elem in data.get('elements', []):
                # node 直接有 lat/lon，way 需要用 center
                if elem['type'] == 'node':
                    lat, lng = elem['lat'], elem['lon']
                elif 'center' in elem:
                    lat, lng = elem['center']['lat'], elem['center']['lon']
                else:
                    continue

                osm_id = f"{elem['type']}/{elem['id']}"
                tags = elem.get('tags', {})
                name = tags.get('name', tags.get('name:zh', ''))

                if not name:
                    continue

                if osm_id not in all_places:
                    # 判斷類型
                    ptype = (tags.get('amenity') or tags.get('shop') or
                             tags.get('office') or tags.get('tourism') or
                             tags.get('leisure') or 'other')

                    all_places[osm_id] = {
                        'osm_id': osm_id,
                        'name': name,
                        'lat': lat,
                        'lng': lng,
                        'place_type': ptype,
                        'address': tags.get('addr:full', tags.get('addr:street', ''))
                    }

            print(f"    累計找到 {len(all_places)} 個有名稱的地點")

        except Exception as e:
            print(f"    查詢失敗: {e}")

        time.sleep(2)  # 禮貌性延遲

    return all_places


def generate_supplementary_points(existing_count, target_count):
    """
    若 OSM 地點不足，在麥寮鄉範圍內生成模擬地點
    使用道路沿線的隨機點，確保位置合理
    """
    south, west, north, east = MAILIAO_BBOX
    needed = target_count - existing_count
    print(f"\n  OSM 地點不足，補充生成 {needed} 個模擬地點...")

    # 麥寮鄉的主要聚落中心，模擬地點會在這些點附近生成
    settlement_centers = [
        (23.7536, 120.2522, "麥寮"),
        (23.7480, 120.2380, "橋頭"),
        (23.7620, 120.2600, "沙崙後"),
        (23.7400, 120.2450, "施厝寮"),
        (23.7700, 120.2400, "許厝寮"),
        (23.7350, 120.2550, "雷厝"),
        (23.7580, 120.2200, "興化厝"),
        (23.7450, 120.2650, "崙後"),
    ]

    place_names = [
        "商店", "小吃店", "雜貨店", "早餐店", "飲料店",
        "美髮院", "洗衣店", "五金行", "文具店", "水電行",
        "機車行", "汽車保養廠", "農藥行", "種苗店", "鐵工廠",
        "豆腐工坊", "碾米廠", "魚塭", "養殖場", "飼料行",
        "宮廟", "社區活動中心", "土地公廟", "公園", "籃球場",
    ]

    supplementary = []
    for i in range(needed):
        # 在聚落中心附近隨機偏移 (約 200~800 公尺)
        center = random.choice(settlement_centers)
        offset_lat = random.gauss(0, 0.003)  # ~300m 標準差
        offset_lng = random.gauss(0, 0.003)
        lat = max(south, min(north, center[0] + offset_lat))
        lng = max(west, min(east, center[1] + offset_lng))

        name_type = place_names[i % len(place_names)]
        village = center[2]
        name = f"{village}{name_type}{i + 1}"

        supplementary.append({
            'osm_id': f"sim/{i + 1}",
            'name': name,
            'lat': round(lat, 6),
            'lng': round(lng, 6),
            'place_type': 'simulated',
            'address': f"雲林縣麥寮鄉{village}"
        })

    return supplementary


def store_locations(conn, places):
    """將地點存入資料庫"""
    cursor = conn.cursor()
    count = 0
    for place in places:
        try:
            cursor.execute(
                'INSERT OR IGNORE INTO locations (osm_id, name, lat, lng, place_type, address) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (place['osm_id'], place['name'], place['lat'], place['lng'],
                 place['place_type'], place['address'])
            )
            if cursor.rowcount > 0:
                count += 1
        except Exception as e:
            print(f"  儲存失敗 {place['name']}: {e}")
    conn.commit()
    return count


def main():
    print(f"=== 從 OpenStreetMap 取得麥寮鄉地點 (免費) ===\n")
    print(f"目標: {TARGET_LOCATIONS} 個地點")
    print(f"範圍: {MAILIAO_BBOX}\n")

    conn = create_db()

    # Phase 1: 從 OSM 取得真實地點
    print("[Phase 1] OpenStreetMap Overpass API 查詢")
    osm_places = fetch_from_overpass()
    osm_list = list(osm_places.values())

    # Phase 2: 如果不夠，補充模擬地點
    if len(osm_list) < TARGET_LOCATIONS:
        supplement = generate_supplementary_points(len(osm_list), TARGET_LOCATIONS)
        all_places = osm_list + supplement
    else:
        # 如果超過 100 個，隨機取 100 個
        all_places = random.sample(osm_list, TARGET_LOCATIONS) if len(osm_list) > TARGET_LOCATIONS else osm_list

    # 存入資料庫
    count = store_locations(conn, all_places[:TARGET_LOCATIONS])

    cursor = conn.cursor()
    cursor.execute('SELECT COUNT(*) FROM locations')
    total = cursor.fetchone()[0]

    cursor.execute('SELECT COUNT(*) FROM locations WHERE place_type != "simulated"')
    real_count = cursor.fetchone()[0]

    cursor.execute('SELECT COUNT(*) FROM locations WHERE place_type = "simulated"')
    sim_count = cursor.fetchone()[0]

    print(f"\n=== 結果 ===")
    print(f"  OSM 真實地點: {real_count} 個")
    print(f"  模擬補充地點: {sim_count} 個")
    print(f"  資料庫總計:   {total} 個")

    # 顯示前 10 個地點
    cursor.execute('SELECT id, name, lat, lng, place_type FROM locations LIMIT 10')
    print(f"\n前 10 個地點:")
    for row in cursor.fetchall():
        print(f"  [{row[0]:3d}] {row[1]:20s}  ({row[2]:.4f}, {row[3]:.4f})  [{row[4]}]")

    conn.close()


if __name__ == '__main__':
    main()
