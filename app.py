"""
Streamlit-приложение: прогноз спроса на такси в NYC на следующий час.
"""
import os
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.model_loader import load_artifacts
from src.inference import (
    get_predictable_timestamps,
    predict_at_timestamp,
)
from src.map_builder import build_choropleth_map


# ---------- Пути ----------
HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(HERE, 'artifacts')


# ---------- Конфигурация страницы ----------
st.set_page_config(
    page_title='NYC Taxi Demand',
    page_icon='🚕',
    layout='wide',
)


# ---------- Загрузка артефактов (кэшируется) ----------
@st.cache_resource(show_spinner='Загружаем модель и данные...')
def load_all():
    model, scaler, metadata = load_artifacts(ARTIFACTS_DIR)
    full_df = pd.read_parquet(os.path.join(ARTIFACTS_DIR, 'full_data.parquet'))
    zone_lookup = pd.read_parquet(os.path.join(ARTIFACTS_DIR, 'zone_lookup.parquet'))
    return model, scaler, metadata, full_df, zone_lookup


model, scaler, metadata, full_df, zone_lookup = load_all()


# ---------- Заголовок ----------
st.title('🚕 Прогноз спроса на такси в Нью-Йорке')
st.caption(
    f"Модель TCN · топ-{metadata['num_zones']} зон · "
    f"окно истории {metadata['n_steps']} ч · "
    f"горизонт {metadata['horizon']} ч · "
    f"калибровка × {metadata.get('calibration_factor', 1.0):.4f}"
)


# ---------- Выбор времени прогноза ----------
predictable_ts = get_predictable_timestamps(
    full_df, n_steps=metadata['n_steps'], horizon=metadata['horizon']
)

# Слайдер со всеми доступными часами
all_ts = pd.DatetimeIndex(predictable_ts)

# По умолчанию — последний доступный час
default_idx = len(all_ts) - 1

selected_ts = st.sidebar.select_slider(
    'Время, на которое прогнозируем (UTC)',
    options=list(all_ts),
    value=all_ts[default_idx],
    format_func=lambda x: pd.Timestamp(x).strftime('%Y-%m-%d %H:%M'),
)

apply_calibration = st.sidebar.checkbox(
    'Применить калибровку',
    value=True,
    help=f"Домножает прогноз на factor = "
         f"{metadata.get('calibration_factor', 1.0):.4f} "
         f"(компенсация систематического занижения модели)",
)

st.sidebar.markdown('---')
st.sidebar.markdown(
    "**Что показывает карта:**\n"
    "- Прогноз количества поездок **на следующий час**\n"
    "- Каждая зона — полигон, окрашенный по величине прогноза\n"
    "- Наведите курсор на зону, чтобы увидеть детали"
)


# ---------- Инференс ----------
value_col = 'pred_calibrated' if apply_calibration else 'pred_trips'

with st.spinner('Считаем прогноз...'):
    preds = predict_at_timestamp(
        model=model,
        metadata=metadata,
        full_df=full_df,
        target_timestamp=selected_ts,
        apply_calibration=apply_calibration,
    )

if preds.empty:
    st.error(
        'Не удалось получить прогноз: для выбранного времени '
        'нет достаточной истории.'
    )
    st.stop()


# ---------- Верхние метрики ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric('Зон в прогнозе', len(preds))
c2.metric('Суммарный спрос',
          f"{preds[value_col].sum():,.0f} поездок")
c3.metric('Средний спрос',
          f"{preds[value_col].mean():.1f} поездок/час")

top_idx = preds[value_col].idxmax()
top_zone_id = int(preds.loc[top_idx, 'zone_id'])
zone_name_rows = zone_lookup.loc[zone_lookup['zone_id'] == top_zone_id, 'Zone']
top_zone_name = (zone_name_rows.iloc[0]
                 if len(zone_name_rows) else f'Zone {top_zone_id}')
c4.metric('Топ-зона', f"{top_zone_name}",
          f"{preds[value_col].max():.1f} поездок")


# ---------- Карта ----------
st.subheader(
    f"Прогноз на {pd.Timestamp(selected_ts).strftime('%Y-%m-%d %H:%M')} "
    f"(следующий час)"
)

m = build_choropleth_map(
    predictions=preds,
    geojson_path=os.path.join(ARTIFACTS_DIR, 'nyc_zones.geojson'),
    zone_lookup=zone_lookup,
    value_col=value_col,
)
st_folium(m, width=1200, height=650, returned_objects=[])


# ---------- Таблица ----------
st.subheader('Топ-15 зон по прогнозу')

table = preds.merge(zone_lookup, on='zone_id', how='left')
table = table[[
    'zone_id', 'Borough', 'Zone',
    'pred_trips', 'pred_calibrated',
]]
table = table.rename(columns={
    'zone_id': 'Zone ID',
    'Borough': 'Боро',
    'Zone': 'Название',
    'pred_trips': 'Прогноз без калибровки',
    'pred_calibrated': 'Прогноз с калибровкой',
})
table = table.sort_values('Прогноз с калибровкой',
                          ascending=False).head(15)
st.dataframe(table, use_container_width=True, hide_index=True)


# ---------- Скачивание ----------
csv_bytes = (
    preds.merge(zone_lookup, on='zone_id', how='left')
    .to_csv(index=False)
    .encode('utf-8')
)
st.download_button(
    '📥 Скачать полный прогноз (CSV)',
    data=csv_bytes,
    file_name=f"nyc_demand_{pd.Timestamp(selected_ts).strftime('%Y%m%d_%H%M')}.csv",
    mime='text/csv',
)