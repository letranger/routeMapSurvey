"""
路徑規劃研究 - 設定檔
全部使用免費 API (OpenStreetMap + OSRM)，不需要 API key
"""
import os

# SQLite 資料庫路徑
DB_PATH = os.path.join(os.path.dirname(__file__), 'locations.db')

# 麥寮鄉範圍 (bounding box)
# 南, 西, 北, 東
MAILIAO_BBOX = (23.71, 120.19, 23.80, 120.30)

# 麥寮鄉中心座標
MAILIAO_CENTER = (23.7547, 120.2519)

# 起點 (也是終點，形成環狀路線)
START_LOCATION = "麥寮鄉公所"
START_LAT = 23.7536
START_LNG = 120.2522

# 研究參數
TARGET_LOCATIONS = 100   # 目標取得地點數
SAMPLE_SIZE = 50         # 初始抽樣數
KEEP_PERCENTAGES = list(range(100, 0, -10))  # [100, 90, 80, ..., 10] 保留百分比

# OSRM 免費伺服器
OSRM_BASE_URL = "http://router.project-osrm.org"
