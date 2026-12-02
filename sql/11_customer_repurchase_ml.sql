-- Phase 11 candidate schema. The Python runner loads, validates and renames this set.
-- @candidate
CREATE TABLE _s11_snapshot (
  customer_unique_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NOT NULL,
  prediction_ts DATETIME(6) NULL,
  first_purchase_day DATE NOT NULL,
  eligible TINYINT UNSIGNED NOT NULL,
  exclusion_reason VARCHAR(128) NULL,
  first_gmv DECIMAL(14,2) NULL,
  features JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (scenario,customer_unique_id), KEY ix_prediction (scenario,prediction_ts)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_label (
  customer_unique_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NOT NULL,
  horizon_days TINYINT UNSIGNED NOT NULL,
  target VARCHAR(24) CHARACTER SET ascii NOT NULL,
  split VARCHAR(24) CHARACTER SET ascii NOT NULL,
  label TINYINT UNSIGNED NULL,
  event_ts DATETIME(6) NULL,
  window_end_ts DATETIME(6) NULL,
  confirmation_end_ts DATETIME(6) NULL,
  freeze_ts DATETIME(6) NULL,
  censor_reason VARCHAR(128) NULL,
  metadata JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (scenario,target,horizon_days,customer_unique_id), KEY ix_split (scenario,target,horizon_days,split)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_prediction (
  customer_unique_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NOT NULL,
  horizon_days TINYINT UNSIGNED NOT NULL,
  target VARCHAR(24) CHARACTER SET ascii NOT NULL,
  model VARCHAR(80) CHARACTER SET ascii NOT NULL,
  split VARCHAR(24) CHARACTER SET ascii NOT NULL,
  prediction_ts DATETIME(6) NOT NULL,
  probability DOUBLE NOT NULL CHECK (probability BETWEEN 0 AND 1),
  label TINYINT UNSIGNED NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (scenario,target,horizon_days,model,customer_unique_id), KEY ix_rank (scenario,split,probability)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_model_metrics (
  record_id BIGINT UNSIGNED NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NULL,
  horizon_days TINYINT UNSIGNED NULL,
  target VARCHAR(24) CHARACTER SET ascii NULL,
  model VARCHAR(80) CHARACTER SET ascii NULL,
  payload JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (record_id), KEY ix_model (scenario,target,horizon_days,model)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_budget (
  record_id BIGINT UNSIGNED NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NULL,
  horizon_days TINYINT UNSIGNED NULL,
  target VARCHAR(24) CHARACTER SET ascii NULL,
  model VARCHAR(80) CHARACTER SET ascii NULL,
  payload JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (record_id), KEY ix_model (scenario,target,horizon_days,model)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_segmentation (
  customer_unique_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NOT NULL,
  prediction_ts DATETIME(6) NOT NULL,
  segment VARCHAR(100) NULL,
  payload JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (scenario,customer_unique_id), KEY ix_segment (scenario,segment)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_action (
  customer_unique_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NOT NULL,
  prediction_ts DATETIME(6) NOT NULL,
  validation_status VARCHAR(96) NOT NULL,
  payload JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (scenario,customer_unique_id), KEY ix_status (validation_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- @candidate
CREATE TABLE _s11_recommendation (
  customer_unique_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  scenario CHAR(2) CHARACTER SET ascii NOT NULL,
  prediction_ts DATETIME(6) NOT NULL,
  policy VARCHAR(100) NOT NULL,
  candidate_rank TINYINT UNSIGNED NOT NULL,
  recommended_category VARCHAR(128) NOT NULL,
  payload JSON NOT NULL,
  run_id VARCHAR(32) CHARACTER SET ascii NOT NULL,
  PRIMARY KEY (scenario,customer_unique_id,policy,candidate_rank), KEY ix_category (recommended_category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
