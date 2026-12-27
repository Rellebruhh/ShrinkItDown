"""Small deterministic SVG helpers for evaluation charts."""

from xml.etree import ElementTree as ET


def add(parent, tag, content=None, **attributes):
    node = ET.SubElement(
        parent, tag, {key.replace("_", "-"): str(value) for key, value in attributes.items()}
    )
    node.text = content
    return node


def canvas(title, width, height):
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
        role="img",
        attrib={"font-family": "sans-serif"},
    )
    add(root, "title", title)
    add(root, "rect", width=width, height=height, fill="#ffffff")
    add(root, "text", title, x=32, y=34, font_size=20, font_weight="bold", fill="#172536")
    return root


def number(value):
    return f"{value:.4g}"


def limits(values):
    low, high = min(values), max(values)
    padding = (high - low) * 0.10 if high != low else max(abs(high) * 0.10, 1e-9)
    return max(0, low - padding), high + padding


def axes(root, bounds, x_limits, y_limits, x_label, y_label):
    left, top, width, height = bounds
    x_min, x_max = x_limits
    y_min, y_max = y_limits

    def x_pos(value):
        return round(left + width * ((value - x_min) / (x_max - x_min)), 3)

    def y_pos(value):
        return round(top + height * ((y_max - value) / (y_max - y_min)), 3)

    for i in range(6):
        x_value = x_min + (x_max - x_min) * i / 5
        y_value = y_min + (y_max - y_min) * i / 5
        x, y = x_pos(x_value), y_pos(y_value)
        add(root, "line", x1=x, x2=x, y1=top, y2=top + height, stroke="#e3e9ef")
        add(root, "line", x1=left, x2=left + width, y1=y, y2=y, stroke="#e3e9ef")
        add(root, "text", number(x_value), x=x, y=top + height + 18, text_anchor="middle", font_size=11)
        add(root, "text", number(y_value), x=left - 8, y=y + 4, text_anchor="end", font_size=11)

    add(root, "rect", x=left, y=top, width=width, height=height, fill="none", stroke="#607487")
    add(root, "text", x_label, x=left + width / 2, y=top + height + 42, text_anchor="middle", font_size=13)
    add(
        root, "text", y_label, x=23, y=top + height / 2, text_anchor="middle", font_size=13,
        transform=f"rotate(-90 23 {top + height / 2})",
    )
    return x_pos, y_pos


def write_svg(root, path):
    ET.indent(root, space="  ")
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def scatter(path, title, subtitle, points, x_label, y_label, percent=False):
    legend_width = max(360, max((len(point["label"]) * 8 + 44 for point in points), default=0))
    height = max(440, 140 + 24 * len(points))
    root = canvas(title, 780 + legend_width, height)
    add(root, "text", subtitle, x=32, y=57, font_size=13, fill="#46566a")
    if points:
        x_pos, y_pos = axes(
            root, (105, 93, 615, height - 175), limits([point["x"] for point in points]),
            (0, 100) if percent else limits([point["y"] for point in points]), x_label, y_label,
        )
        for index, point in enumerate(points, 1):
            x, y = x_pos(point["x"]), y_pos(point["y"])
            row = 92 + 24 * index
            marker = add(root, "g", data_run_id=point["id"])
            add(marker, "title", point["label"])
            add(marker, "circle", cx=x, cy=y, r=6, fill=point["color"], fill_opacity=0.65)
            add(marker, "text", str(index), x=x + 8, y=y - 6, font_size=10)
            add(marker, "circle", cx=756, cy=row - 4, r=5, fill=point["color"])
            add(marker, "text", f"{index}. {point['label']}", x=769, y=row, font_size=13)
    else:
        add(root, "text", "No measurements available.", x=32, y=105, font_size=15)
    write_svg(root, path)
