"""Chart helpers: each one builds the ECharts option for one chart type."""

import numpy as np
import pandas as pd
import streamlit as st

GREY = "#8c8c8c"
BLUES = ["#f7fbff", "#08519c"]
VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]
RED_BLUE = ["#2166ac", "#f7f7f7", "#b2182b"]
EVERY_LABEL = {"interval": 0}


def axis(kind, name, percent=False, **extra) -> dict:
    settings = {"type": kind, "name": name, "nameLocation": "middle"}
    if percent:
        settings.update({"min": 0, "max": 1, "axisLabel": {"formatter": "percent"}})
    settings.update(extra)
    return settings


def text_labels(categories):
    """Write every text label, and tilt long ones so they do not overlap."""
    if pd.api.types.is_numeric_dtype(categories):
        return {}
    labels = dict(EVERY_LABEL)
    if categories.astype(str).str.len().max() > 12:
        labels["rotate"] = 20
    return {"axisLabel": labels}


def color_legend(column, colors):
    return {
        "type": "piecewise",
        "dimension": column,
        "categories": list(colors),
        "inRange": {"color": list(colors.values())},
        "orient": "horizontal",
        "left": "center",
        "bottom": 0,
    }


def bar(
    data,
    x,
    y,
    *,
    title,
    alt,
    x_name="",
    y_name="",
    horizontal=False,
    percent=False,
    color_by=None,
    colors=None,
    error=None,
    average=None,
    labels=None,
    value_axis=None,
    tooltip=(),
    height=None,
):
    columns = [y] if isinstance(y, str) else list(y)
    if percent:
        # The tooltip's percent format applies to every number, so counts become text
        numbers = [c for c in tooltip if pd.api.types.is_numeric_dtype(data[c])]
        data = data.assign(**{c: data[c].map("{:,}".format) for c in numbers})
    category_axis = axis("category", x_name)
    category_axis.update(text_labels(data[x]))
    if horizontal:
        category_axis.update({"inverse": True, "axisLabel": EVERY_LABEL})
    number_axis = axis("value", y_name, percent, **(value_axis or {}))
    series = []
    for column in columns:
        one = {
            "type": "bar",
            "name": column,
            "encode": {"x": x, "y": column, "tooltip": [column, *tooltip]},
        }
        if horizontal:
            one["encode"].update({"x": column, "y": x})
        if labels:
            one["label"] = {
                "show": True,
                "position": "right" if horizontal else "top",
                "formatter": labels,
            }
        series.append(one)
    if average is not None:
        series[0]["markLine"] = {
            "symbol": "none",
            "label": {"show": False},
            "data": [{"yAxis": average}],
        }
    if error:
        # ECharts has no error bars: each one is a short line across the end of bar i
        ends = zip(data[columns[0]] - data[error], data[columns[0]] + data[error])
        series.append(
            {
                "type": "lines",
                "coordinateSystem": "cartesian2d",
                "silent": True,
                "z": 3,
                "lineStyle": {"color": "#333333", "width": 2, "opacity": 1},
                "data": [
                    {"coords": [[low, i], [high, i]]}
                    for i, (low, high) in enumerate(ends)
                ],
            }
        )
    option = {
        "title": {"text": title},
        "dataset": {"source": data},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "xAxis": number_axis if horizontal else category_axis,
        "yAxis": category_axis if horizontal else number_axis,
        "series": series,
    }
    if percent:
        option["tooltip"]["valueFormatter"] = "percent"
    if len(columns) > 1:
        option["legend"] = {}
    if color_by and colors:
        option["visualMap"] = color_legend(
            color_by,
            {name: colors[name] for name in colors if name in set(data[color_by])},
        )
    if horizontal and height is None:
        height = 90 + 24 * len(data)
    st.echarts_chart(option, height=height or 350, alt=alt)


def line(
    data,
    x,
    y,
    *,
    title,
    alt,
    group=None,
    x_name="",
    y_name="",
    percent=False,
    markers=False,
    bold=None,
    diagonal=False,
    threshold=None,
    point=None,
    height=350,
):
    datasets = [{"source": data}]
    if group:
        names = [str(name) for name in data[group].unique()]
        datasets += [
            {"transform": {"type": "filter", "config": {"dimension": group, "=": name}}}
            for name in names
        ]
        lines = [(name, i + 1, y) for i, name in enumerate(names)]
    else:
        lines = [(column, 0, column) for column in ([y] if isinstance(y, str) else y)]
    series = [
        {
            "type": "line",
            "name": name,
            "datasetIndex": index,
            "encode": {"x": x, "y": column},
            "showSymbol": markers,
            "symbolSize": 7,
            "lineStyle": {"width": 4 if name == bold else 2},
        }
        for name, index, column in lines
    ]
    if threshold:
        value, text = threshold
        series[0]["markLine"] = {
            "symbol": "none",
            "label": {"formatter": text, "position": "insideStartTop"},
            "data": [{"yAxis": value}],
        }
    if point:
        series[0]["markPoint"] = {
            "symbol": "circle",
            "symbolSize": 14,
            "label": {"show": False},
            "itemStyle": {"color": "#e45756"},
            "data": [{"coord": list(point)}],
        }
    if diagonal:
        series.append(
            {
                "type": "line",
                "data": [[0, 0], [1, 1]],
                "showSymbol": False,
                "silent": True,
                "tooltip": {"show": False},
                "lineStyle": {"type": "dotted", "color": GREY},
            }
        )
    whole_numbers = pd.api.types.is_integer_dtype(data[x])
    option = {
        "title": {"text": title},
        "dataset": datasets,
        "tooltip": {"trigger": "axis"},
        "xAxis": axis(
            "value", x_name, scale=True, minInterval=1 if whole_numbers else 0
        ),
        "yAxis": axis("value", y_name, percent, scale=True),
        "series": series,
    }
    if percent:
        option["tooltip"]["valueFormatter"] = "percent"
    if len(lines) > 1:
        option["legend"] = {}
    st.echarts_chart(option, height=height, alt=alt)


def histogram(
    values,
    *,
    title,
    alt,
    x_name="",
    y_name="rows",
    bins=50,
    colors=None,
    height=350,
):
    """Histogram of one Series, or of several given as {name: Series}."""
    groups = values if isinstance(values, dict) else {y_name: values}
    everything = pd.concat(list(groups.values())).dropna()
    if pd.api.types.is_numeric_dtype(everything):
        edges = np.histogram_bin_edges(everything, bins=bins)
        middles = (edges[:-1] + edges[1:]) / 2
        counts = pd.DataFrame(
            {
                name: np.histogram(group.dropna(), edges)[0]
                for name, group in groups.items()
            }
        )
        counts.insert(
            0,
            "bin",
            [
                np.format_float_positional(m, precision=3, fractional=False, trim="-")
                for m in middles
            ],
        )
    else:
        counts = pd.DataFrame(
            {name: group.value_counts() for name, group in groups.items()}
        ).fillna(0)
        counts = counts.rename_axis("bin").reset_index()
    series = []
    for i, name in enumerate(groups):
        style = {"borderRadius": 0, "opacity": 0.65 if len(groups) > 1 else 1}
        if colors:
            style["color"] = colors[i]
        series.append(
            {
                "type": "bar",
                "name": name,
                "encode": {"x": "bin", "y": name},
                "barGap": "-100%",
                "barCategoryGap": "0%",
                "itemStyle": style,
            }
        )
    x_axis = axis("category", x_name)
    x_axis.update(text_labels(everything))
    option = {
        "title": {"text": title},
        "dataset": {"source": counts},
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "localized",
        },
        "xAxis": x_axis,
        "yAxis": axis("value", y_name),
        "series": series,
    }
    if len(groups) > 1:
        option["legend"] = {}
    st.echarts_chart(option, height=height, alt=alt)


def heatmap(
    table,
    *,
    title,
    alt,
    colors,
    low,
    high,
    labels=None,
    x_name="",
    y_name="",
    show_scale=True,
    label_size=12,
    turn_labels=False,
    height=350,
):
    # ECharts wants one row per cell: the columns "row", "column" and "value"
    cells = (
        table.rename_axis(index="row", columns="column")
        .stack()
        .reset_index(name="value")
    )
    cells[["row", "column"]] = cells[["row", "column"]].astype(str)
    cell = {
        "type": "heatmap",
        "encode": {
            "x": "column",
            "y": "row",
            "value": "value",
            "tooltip": ["row", "column", "value"],
        },
    }
    if labels is not None:
        cells["label"] = labels.to_numpy().ravel()
        cell["label"] = {"show": True, "formatter": "{@label}", "fontSize": label_size}
    x_labels = dict(EVERY_LABEL)
    if turn_labels:
        x_labels["rotate"] = 60
    x_axis = axis("category", x_name, axisLabel=x_labels)
    option = {
        "title": {"text": title},
        "dataset": {"source": cells},
        "tooltip": {},
        "xAxis": x_axis,
        "yAxis": axis("category", y_name, inverse=True, axisLabel=EVERY_LABEL),
        "visualMap": {
            "dimension": "value",
            "min": low,
            "max": high,
            "inRange": {"color": colors},
            "show": show_scale,
            "calculable": True,
            "orient": "vertical",
            "right": 0,
            "top": "middle",
        },
        "series": [cell],
    }
    st.echarts_chart(option, height=height, alt=alt)


def scatter(
    data,
    x,
    y,
    *,
    title,
    alt,
    x_name="",
    y_name="",
    tooltip=(),
    jitter=False,
    height=350,
):
    x_axis = (
        axis("category", x_name, jitter=60)
        if jitter
        else axis("value", x_name, scale=True)
    )
    option = {
        "title": {"text": title},
        "dataset": {"source": data},
        "tooltip": {},
        "xAxis": x_axis,
        "yAxis": axis("value", y_name, scale=True),
        "series": [
            {
                "type": "scatter",
                "symbolSize": 8,
                "itemStyle": {"opacity": 0.6},
                "encode": {"x": x, "y": y, "tooltip": [x, y, *tooltip]},
            }
        ],
    }
    st.echarts_chart(option, height=height, alt=alt)
