"""
Module 9 — Data Storage: lược đồ CSDL SQLite.

Thiết kế chuẩn hóa để tránh trùng dữ liệu:

  flight_sessions 1───* victims 1───* detections
        │                 │
        │                 └───* missions 1───* mission_events
        ├───* telemetry
        └───* performance_stats (session_id có thể NULL với benchmark độc lập)

* victims: MỘT dòng cho mỗi nạn nhân (UNIQUE(session_id, track_id)), cập nhật
  dần (last_seen, best_confidence, vị trí hợp nhất) thay vì thêm dòng mới mỗi frame.
* detections: lấy mẫu theo thời gian (mặc định ≤ 1 dòng/giây/nạn nhân).
* Tọa độ tách bạch: uav_* (UAV), est_* (ước lượng), verified_* (đã xác minh).
"""

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_info (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS flight_sessions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    name              TEXT NOT NULL,
    started_at        REAL NOT NULL,
    ended_at          REAL,
    status            TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','completed','aborted')),
    video_source      TEXT,
    detector_backend  TEXT,
    model_name        TEXT,
    telemetry_source  TEXT,
    start_lat         REAL,
    start_lon         REAL,
    is_simulated      INTEGER NOT NULL DEFAULT 1,
    frames_processed  INTEGER NOT NULL DEFAULT 0,
    avg_fps           REAL,
    avg_latency_ms    REAL,
    notes             TEXT
);

CREATE TABLE IF NOT EXISTS victims (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          INTEGER NOT NULL REFERENCES flight_sessions(id) ON DELETE CASCADE,
    track_id            INTEGER NOT NULL,
    first_seen          REAL NOT NULL,
    last_seen           REAL NOT NULL,
    detection_count     INTEGER NOT NULL DEFAULT 1,
    best_confidence     REAL NOT NULL,
    last_confidence     REAL NOT NULL,
    est_lat             REAL,
    est_lon             REAL,
    est_uncertainty_m   REAL,
    loc_method          TEXT,
    verified_lat        REAL,
    verified_lon        REAL,
    verified_at         REAL,
    status              TEXT NOT NULL DEFAULT 'detected'
                        CHECK (status IN ('detected','confirmed','false_positive','rescued')),
    priority            TEXT NOT NULL DEFAULT 'medium'
                        CHECK (priority IN ('low','medium','high','critical')),
    snapshot_path       TEXT,
    is_simulated_location INTEGER NOT NULL DEFAULT 1,
    notes               TEXT,
    UNIQUE (session_id, track_id)
);

CREATE TABLE IF NOT EXISTS detections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES flight_sessions(id) ON DELETE CASCADE,
    victim_id    INTEGER NOT NULL REFERENCES victims(id) ON DELETE CASCADE,
    frame_index  INTEGER NOT NULL,
    timestamp    REAL NOT NULL,
    confidence   REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    uav_lat REAL, uav_lon REAL, uav_alt REAL, uav_heading REAL,
    est_lat REAL, est_lon REAL, est_uncertainty_m REAL
);

CREATE TABLE IF NOT EXISTS missions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER REFERENCES flight_sessions(id) ON DELETE SET NULL,
    victim_id     INTEGER NOT NULL REFERENCES victims(id) ON DELETE CASCADE,
    payload       TEXT NOT NULL,      -- JSON list mã vật phẩm
    payload_kg    REAL NOT NULL,
    status        TEXT NOT NULL DEFAULT 'created',
    target_lat    REAL,
    target_lon    REAL,
    distance_m    REAL,
    planned_flight_s REAL,
    created_at    REAL NOT NULL,
    started_at    REAL,
    updated_at    REAL NOT NULL,
    completed_at  REAL,
    operator_note TEXT,
    is_simulated  INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS mission_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id  INTEGER NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    timestamp   REAL NOT NULL,
    status      TEXT NOT NULL,
    message     TEXT
);

CREATE TABLE IF NOT EXISTS telemetry (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES flight_sessions(id) ON DELETE CASCADE,
    timestamp    REAL NOT NULL,
    lat REAL, lon REAL, alt REAL, heading REAL, speed REAL, battery REAL,
    link_quality REAL,
    is_simulated INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS performance_stats (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       INTEGER REFERENCES flight_sessions(id) ON DELETE CASCADE,
    created_at       REAL NOT NULL,
    kind             TEXT NOT NULL CHECK (kind IN ('runtime','benchmark','evaluation','export')),
    backend          TEXT,
    model_name       TEXT,
    device           TEXT,
    imgsz            INTEGER,
    frames           INTEGER,
    fps              REAL,
    latency_mean_ms  REAL,
    latency_p95_ms   REAL,
    preprocess_ms    REAL,
    inference_ms     REAL,
    tracking_ms      REAL,
    model_size_mb    REAL,
    map50            REAL,
    map50_95         REAL,
    precision        REAL,
    recall           REAL,
    dataset          TEXT,
    notes            TEXT,
    extra_json       TEXT
);

CREATE INDEX IF NOT EXISTS idx_victims_session ON victims(session_id);
CREATE INDEX IF NOT EXISTS idx_detections_victim ON detections(victim_id);
CREATE INDEX IF NOT EXISTS idx_detections_session ON detections(session_id);
CREATE INDEX IF NOT EXISTS idx_missions_victim ON missions(victim_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_session ON telemetry(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_perf_kind ON performance_stats(kind, created_at);
"""

VICTIM_STATUSES = ("detected", "confirmed", "false_positive", "rescued")
PRIORITIES = ("low", "medium", "high", "critical")
