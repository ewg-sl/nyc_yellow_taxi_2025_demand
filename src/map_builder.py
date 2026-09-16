"""
Построение интерактивной карты NYC с choropleth-заливкой по прогнозу спроса.
"""
import json
import folium
import pandas as pd
import branca.colormap as cm


def build_choropleth_map(predictions: pd.DataFrame,
                         geojson_path: str,
                         zone_lookup: pd.DataFrame,
                         value_col: str = 'pred_calibrated'):
    """
    Строит choropleth-карту прогноза спроса по такси-зонам NYC.
    """
    with open(geojson_path, 'r', encoding='utf-8') as f:
        geojson = json.load(f)

    # Убеждаемся, что zone_id — int (в GeoJSON он иногда строка)
    for feat in geojson['features']:
        feat['properties']['zone_id'] = int(feat['properties']['zone_id'])

    # Индексируем прогнозы по zone_id
    preds_idx = predictions.set_index('zone_id')

    # Мержим lookup для названий
    zone_info = zone_lookup.set_index('zone_id')

    # Строим colormap
    values = predictions[value_col].astype(float).tolist()
    vmin, vmax = float(min(values)), float(max(values))
    if vmax == vmin:
        vmax = vmin + 1.0

    colormap = cm.LinearColormap(
        colors=['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c'],
        vmin=vmin, vmax=vmax,
        caption='Прогноз спроса (поездок/час)',
    )

    # Карта
    m = folium.Map(
        location=[40.72, -73.98],
        zoom_start=11,
        tiles='CartoDB dark_matter',
    )

    def style_fn(feature):
        zid = int(feature['properties']['zone_id'])
        if zid in preds_idx.index:
            val = float(preds_idx.loc[zid, value_col])
            color = colormap(val)
        else:
            color = '#3a3a3a'
        return {
            'fillColor': color,
            'color': '#111111',
            'weight': 0.8,
            'fillOpacity': 0.75,
        }

    def highlight_fn(feature):
        return {
            'weight': 2.5,
            'color': '#ffffff',
            'fillOpacity': 0.9,
        }

    # Подготовим HTML-тултипы вручную (folium.GeoJsonTooltip не умеет
    # значения из DataFrame, только из properties фичи — поэтому сложим
    # всё нужное в properties заранее)
    for feat in geojson['features']:
        zid = int(feat['properties']['zone_id'])
        if zid in preds_idx.index:
            val = float(preds_idx.loc[zid, value_col])
            feat['properties']['pred_value'] = round(val, 1)
        else:
            feat['properties']['pred_value'] = '—'

        # Название зоны и боро из lookup
        if zid in zone_info.index:
            feat['properties']['zone_name'] = str(zone_info.loc[zid, 'Zone'])
            feat['properties']['borough']   = str(zone_info.loc[zid, 'Borough'])
        else:
            feat['properties']['zone_name'] = f'Zone {zid}'
            feat['properties']['borough']   = '—'

    folium.GeoJson(
        geojson,
        name='demand',
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=['zone_id', 'zone_name', 'borough', 'pred_value'],
            aliases=['Zone ID:', 'Название:', 'Боро:', 'Прогноз (поездок/час):'],
            localize=True,
            sticky=False,
        ),
    ).add_to(m)

    colormap.add_to(m)
    return m