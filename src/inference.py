"""
Построение окон истории и предсказание спроса на следующий час.
"""
import numpy as np
import pandas as pd


def get_available_timestamps(full_df: pd.DataFrame):
    """Возвращает отсортированный список доступных timestamp'ов."""
    return sorted(pd.to_datetime(full_df['timestamp'].unique()))


def get_predictable_timestamps(full_df: pd.DataFrame, n_steps: int, horizon: int):
    """
    Возвращает timestamp'ы, для которых можно сделать прогноз
    (то есть существует вся необходимая история длиной n_steps).
    """
    all_ts = get_available_timestamps(full_df)
    min_ts = pd.Timestamp(all_ts[0]) + pd.Timedelta(hours=n_steps)
    max_ts = pd.Timestamp(all_ts[-1])
    return [ts for ts in all_ts if min_ts <= pd.Timestamp(ts) <= max_ts]


def predict_at_timestamp(model, metadata, full_df, target_timestamp,
                         apply_calibration: bool = True):
    """
    Предсказывает спрос на 1 час вперёд для каждой зоны на момент target_timestamp.

    target_timestamp — час, НА который прогнозируем.
    Окно истории для каждой зоны: n_steps часов, заканчивающихся в target_timestamp - 1ч.

    Возвращает DataFrame: [zone_id, zone_idx, pred_log, pred_trips, pred_calibrated].
    """
    n_steps = metadata['n_steps']
    feature_cols = metadata['feature_names']
    horizon = metadata['horizon']
    cal = metadata.get('calibration_factor', 1.0) if apply_calibration else 1.0

    target_ts = pd.Timestamp(target_timestamp)
    expected_last = target_ts - pd.Timedelta(hours=horizon)

    full_df = full_df.sort_values(['zone_idx', 'timestamp'])

    X_batch = []
    zone_batch = []

    for zone_idx, group in full_df.groupby('zone_idx'):
        # Берём строки строго до target_timestamp
        hist = group[group['timestamp'] < target_ts].tail(n_steps)
        if len(hist) < n_steps:
            continue
        # Последний час в истории должен быть target - 1 (нет пропусков)
        if pd.Timestamp(hist['timestamp'].iloc[-1]) != expected_last:
            continue

        X_batch.append(hist[feature_cols].values.astype(np.float32))
        zone_batch.append(zone_idx)

    if not X_batch:
        return pd.DataFrame(columns=[
            'zone_id', 'zone_idx', 'pred_log', 'pred_trips', 'pred_calibrated'
        ])

    X = np.stack(X_batch)                                  # (N, 48, 38)
    Z = np.array(zone_batch, dtype=np.int32).reshape(-1, 1)

    preds_log = model.predict([X, Z], verbose=0).flatten()
    preds_trips = np.maximum(np.expm1(preds_log), 0.0)
    preds_cal = preds_trips * cal

    idx_to_zone = metadata['idx_to_zone']

    out = pd.DataFrame({
        'zone_idx': zone_batch,
        'pred_log': preds_log,
        'pred_trips': preds_trips,
        'pred_calibrated': preds_cal,
    })
    out['zone_id'] = out['zone_idx'].map(idx_to_zone)
    return out[['zone_id', 'zone_idx', 'pred_log',
                'pred_trips', 'pred_calibrated']].reset_index(drop=True)