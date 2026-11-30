import math

import numpy as np
import pyray as rl

from openpilot.selfdrive.locationd.calibrationd import YAW_LIMITS
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached


class AngleCompass:
  """Bottom-left heading ring with attitude ball, bottom-right live and installation angles."""

  RADIUS_RATIO = 0.13
  MIN_RADIUS = 56.0
  MAX_RADIUS = 140.0
  LEFT_MARGIN = 18
  RIGHT_MARGIN = 40
  DEFAULT_BOTTOM_MARGIN = 70.0  # leaves room for bottom-edge controls
  BALL_RATIO = 0.60
  PITCH_SCALE_DEG = 30.0  # pitch (deg) that moves the horizon from center to ball edge

  CARDINALS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

  def __init__(self):
    self._font = gui_app.font(FontWeight.MEDIUM)

  def render(self, rect: rl.Rectangle, rpy: list[float], install_rpy: list[float] | None = None,
             heading_deg: float | None = None, left_margin: float = 0.0,
             bottom_margin: float = DEFAULT_BOTTOM_MARGIN) -> None:
    angles = np.asarray(rpy, dtype=float)
    if angles.size != 3 or not np.isfinite(angles).all():
      return

    radius = float(np.clip(rect.height * self.RADIUS_RATIO, self.MIN_RADIUS, self.MAX_RADIUS))
    center_x = rect.x + left_margin + radius + self.LEFT_MARGIN
    # reserve room for the heading text under the ring so the widget sits at the bottom
    heading_size = max(14, round(radius * 0.26))
    heading_gap = max(8, round(radius * 0.10))
    center_y = rect.y + rect.height - bottom_margin - heading_size - heading_gap - radius

    yaw_deg = math.degrees(float(angles[2]))
    has_gps = heading_deg is not None and math.isfinite(heading_deg)
    if has_gps:
      heading = float(heading_deg) % 360.0
    else:
      heading = yaw_deg % 360.0

    self._draw_heading_ring(center_x, center_y, radius, float(angles[0]), float(angles[1]), heading)
    self._draw_heading_text(center_x, center_y + radius, radius, heading, has_gps)
    self._draw_angles(rect, radius, angles, install_rpy, bottom_margin)

  def _draw_heading_ring(self, center_x: float, center_y: float, radius: float,
                         roll_rad: float, pitch_rad: float, heading_deg: float) -> None:
    ring_color = rl.Color(255, 255, 255, 235)
    tick_color = rl.Color(255, 255, 255, 220)
    accent_color = rl.Color(86, 235, 219, 255)
    accent_glow = rl.Color(86, 235, 219, 85)
    shadow_color = rl.Color(0, 0, 0, 160)
    center = rl.Vector2(center_x, center_y)

    # Dark halo keeps the instrument readable over bright road scenes
    backdrop_radius = float(radius + max(12, radius * 0.10))
    rl.draw_circle_gradient(int(center_x), int(center_y), backdrop_radius,
                            rl.Color(0, 0, 0, 120), rl.Color(0, 0, 0, 0))

    # Outer glow rings
    rl.draw_ring(center, radius + 2, radius + 5, 0, 360, 64, accent_glow)
    rl.draw_ring(center, radius + 8, radius + 9, 0, 360, 64, rl.Color(86, 235, 219, 45))

    # Compass ring: ticks and cardinal letters rotate with the heading, N points to north
    tick_width = max(2, round(radius * 0.030))
    for degrees in range(0, 360, 15):
      angle = math.radians(degrees - heading_deg)
      major = degrees % 90 == 0
      tick_length = radius * (0.16 if major else 0.075)
      inner_radius = radius - max(3.0, tick_length)
      outer_radius = radius - 4
      start = rl.Vector2(center_x + math.sin(angle) * inner_radius,
                         center_y - math.cos(angle) * inner_radius)
      end = rl.Vector2(center_x + math.sin(angle) * outer_radius,
                       center_y - math.cos(angle) * outer_radius)
      rl.draw_line_ex(start, end, tick_width, accent_color if major else tick_color)
    rl.draw_ring(center, radius - 5, radius, 0, 360, 64, ring_color)

    label_radius = radius * 0.80
    label_size = max(13, round(radius * 0.185))
    for index in range(0, 8, 2):
      label = self.CARDINALS[index]
      angle = math.radians(index * 45 - heading_deg)
      position = rl.Vector2(center_x + math.sin(angle) * label_radius,
                            center_y - math.cos(angle) * label_radius)
      color = accent_color if label == "N" else rl.Color(255, 255, 255, 235)
      self._draw_text_centered(label, position, label_size, color, shadow_color)

    # Gyro attitude ball: sky above the horizon, ground below it
    ball_radius = radius * self.BALL_RATIO
    px_per_deg = ball_radius / self.PITCH_SCALE_DEG
    pitch_offset = float(np.clip(math.degrees(pitch_rad) * px_per_deg, -ball_radius * 0.94, ball_radius * 0.94))
    theta = -roll_rad
    horizon_dir = rl.Vector2(math.cos(theta), math.sin(theta))
    normal = rl.Vector2(-math.sin(theta), math.cos(theta))

    self._draw_ball_half(center, ball_radius, horizon_dir, normal, pitch_offset, -1, rl.Color(24, 88, 155, 225))
    self._draw_ball_half(center, ball_radius, horizon_dir, normal, pitch_offset, 1, rl.Color(122, 78, 45, 225))

    # Glass highlight
    rl.draw_circle_gradient(int(center_x - ball_radius * 0.28), int(center_y - ball_radius * 0.34),
                            float(ball_radius * 0.62), rl.Color(255, 255, 255, 30), rl.Color(255, 255, 255, 0))
    rl.draw_ring(center, ball_radius + 1, ball_radius + 2, 0, 360, 64, rl.Color(0, 0, 0, 90))
    rl.draw_ring(center, ball_radius - 3, ball_radius, 0, 360, 64, rl.Color(255, 255, 255, 235))

    # Pitch ladder
    ladder_width = max(2, round(radius * 0.014))
    for ladder_deg in (-20, -10, 10, 20):
      self._draw_chord(center, horizon_dir, normal, ball_radius, pitch_offset - ladder_deg * px_per_deg,
                       rl.Color(255, 255, 255, 175), ladder_width, 0.62)

    # Horizon line with a soft glow
    self._draw_chord(center, horizon_dir, normal, ball_radius, pitch_offset,
                     rl.Color(86, 235, 219, 90), max(6, round(radius * 0.06)), 0.98)
    self._draw_chord(center, horizon_dir, normal, ball_radius, pitch_offset,
                     rl.Color(255, 255, 255, 240), max(2, round(radius * 0.028)), 0.98)

    # Fixed aircraft symbol with glow
    wing, gap = ball_radius * 0.46, ball_radius * 0.16
    symbol_width = max(3, round(radius * 0.032))
    for width, color in ((symbol_width + max(2, round(radius * 0.022)), accent_glow), (symbol_width, accent_color)):
      rl.draw_line_ex(rl.Vector2(center_x - wing, center_y), rl.Vector2(center_x - gap, center_y), width, color)
      rl.draw_line_ex(rl.Vector2(center_x + gap, center_y), rl.Vector2(center_x + wing, center_y), width, color)
    rl.draw_circle(int(center_x), int(center_y), max(3, round(radius * 0.030)), accent_color)

    # Fixed heading marker at the top of the ring
    marker_width = max(7.0, radius * 0.095)
    tip_y = center_y - radius + 4
    base_y = center_y - radius - marker_width * 1.2
    rl.draw_triangle(rl.Vector2(center_x, tip_y),
                     rl.Vector2(center_x + marker_width * 1.35, base_y - marker_width * 0.45),
                     rl.Vector2(center_x - marker_width * 1.35, base_y - marker_width * 0.45),
                     accent_glow)
    rl.draw_triangle(rl.Vector2(center_x, tip_y),
                     rl.Vector2(center_x + marker_width, base_y),
                     rl.Vector2(center_x - marker_width, base_y),
                     accent_color)

  @staticmethod
  def _draw_ball_half(center: rl.Vector2, radius: float, horizon_dir: rl.Vector2, normal: rl.Vector2,
                      offset: float, side: float, color: rl.Color) -> None:
    """Fill one side of the ball (side=-1 sky, side=+1 ground) below/above the horizon chord."""
    if abs(offset) >= radius - 0.5:
      rl.draw_circle(int(center.x), int(center.y), int(radius), color)
      return

    half = math.sqrt(radius * radius - offset * offset)
    base_x = center.x + normal.x * offset
    base_y = center.y + normal.y * offset
    start_angle = math.atan2(base_y - horizon_dir.y * half - center.y, base_x - horizon_dir.x * half - center.x)
    end_angle = math.atan2(base_y + horizon_dir.y * half - center.y, base_x + horizon_dir.x * half - center.x)

    two_pi = 2 * math.pi
    sweep = (end_angle - start_angle) % two_pi
    target_angle = (math.atan2(normal.y * side, normal.x * side) - start_angle) % two_pi
    if target_angle > sweep:
      sweep -= two_pi

    segments = max(10, int(radius * 0.6))
    points = [rl.Vector2(center.x, center.y)]
    for index in range(segments + 1):
      angle = start_angle + sweep * index / segments
      points.append(rl.Vector2(center.x + math.cos(angle) * radius, center.y + math.sin(angle) * radius))

    # this raylib build culls clockwise triangles, keep the fan counter-clockwise
    cross = ((points[1].x - points[0].x) * (points[2].y - points[0].y) -
             (points[2].x - points[0].x) * (points[1].y - points[0].y))
    if cross > 0:
      points[1:] = list(reversed(points[1:]))
    rl.draw_triangle_fan(points, len(points), color)

  @staticmethod
  def _draw_chord(center: rl.Vector2, direction: rl.Vector2, normal: rl.Vector2, radius: float,
                  offset: float, color: rl.Color, width: float, shrink: float) -> None:
    if abs(offset) >= radius:
      return
    half = math.sqrt(radius * radius - offset * offset) * shrink
    base_x = center.x + normal.x * offset
    base_y = center.y + normal.y * offset
    rl.draw_line_ex(rl.Vector2(base_x - direction.x * half, base_y - direction.y * half),
                    rl.Vector2(base_x + direction.x * half, base_y + direction.y * half), width, color)

  def _draw_heading_text(self, center_x: float, top_y: float, radius: float, heading_deg: float, has_gps: bool) -> None:
    text = f"{heading_deg:03.0f}° {self._cardinal(heading_deg)}"
    source = "GPS" if has_gps else "GYRO"
    text_size = max(14, round(radius * 0.26))
    source_size = max(10, round(radius * 0.18))
    gap = max(6, round(radius * 0.08))
    text_width = measure_text_cached(self._font, text, text_size).x
    total_width = text_width + gap + measure_text_cached(self._font, source, source_size).x
    x = center_x - total_width / 2
    y = top_y + max(8, round(radius * 0.10))

    pad_x = max(6, round(radius * 0.08))
    pad_y = max(2, round(radius * 0.03))
    background = rl.Rectangle(x - pad_x, y - pad_y, total_width + 2 * pad_x, text_size + 2 * pad_y)
    rl.draw_rectangle_rounded(background, 0.5, 10, rl.Color(0, 0, 0, 110))

    shadow_color = rl.Color(0, 0, 0, 160)
    self._draw_text(text, x, y, text_size, rl.Color(255, 255, 255, 240), shadow_color)
    self._draw_text(source, x + text_width + gap, y + text_size - source_size, source_size,
                    rl.Color(86, 235, 219, 230) if has_gps else rl.Color(255, 255, 255, 180), shadow_color)

  def _draw_angles(self, rect: rl.Rectangle, radius: float, angles: np.ndarray,
                   install_rpy: list[float] | None, bottom_margin: float) -> None:
    label_color = rl.Color(255, 255, 255, 205)
    text_color = rl.Color(255, 255, 255, 245)
    dim_color = rl.Color(255, 255, 255, 170)
    accent_color = rl.Color(86, 235, 219, 235)
    shadow_color = rl.Color(0, 0, 0, 190)

    labels = ("PITCH", "YAW", "ROLL")
    value_texts = [f"{math.degrees(float(value)):+.1f}°" for value in (angles[1], angles[2], angles[0])]

    label_size = max(13, round(radius * 0.29))
    value_size = max(16, round(radius * 0.43))
    small_size = max(11, round(radius * 0.21))
    header_size = max(10, round(radius * 0.16))
    row_spacing = round(max(label_size, value_size) * 1.24)

    x_right = rect.x + rect.width - self.RIGHT_MARGIN
    y_bottom = rect.y + rect.height - bottom_margin

    label_width = max(measure_text_cached(self._font, label, label_size).x for label in labels)
    value_width = max(measure_text_cached(self._font, text, value_size).x for text in value_texts)
    gap = max(8, round(radius * 0.12))

    inst_label = "INST"
    inst_values = self._install_values(install_rpy)
    inst_label_width = measure_text_cached(self._font, inst_label, small_size).x
    inst_values_width = measure_text_cached(self._font, inst_values, small_size).x
    inst_gap = max(5, round(radius * 0.05))
    inst_total = inst_label_width + inst_gap + inst_values_width

    margin = self._yaw_margin(install_rpy)
    margin_label = "YAW MARGIN"
    margin_value = "--" if margin is None else f"{margin:.2f}°"
    margin_label_width = measure_text_cached(self._font, margin_label, small_size).x
    margin_value_width = measure_text_cached(self._font, margin_value, small_size).x
    margin_total = margin_label_width + gap + margin_value_width
    content_left = x_right - max(label_width + gap + value_width, inst_total, margin_total)

    # Vertical layout anchored at the bottom
    line_gap = max(3, round(small_size * 0.30))
    margin_y = y_bottom - small_size
    install_y = margin_y - small_size - line_gap
    separator_y = install_y - round(small_size * 0.55)
    bottom_row_y = separator_y - round(small_size * 0.55) - value_size
    top_row_y = bottom_row_y - (len(labels) - 1) * row_spacing
    header_y = top_row_y - header_size - max(6, round(radius * 0.06))

    # Glass card with accent border and stripe
    pad_x = max(16, round(radius * 0.18))
    pad_y = max(10, round(radius * 0.12))
    card_left = content_left - pad_x
    card_right = min(x_right + pad_x, rect.x + rect.width - 8)
    card_top = header_y - pad_y
    card_bottom = margin_y + small_size + pad_y
    card = rl.Rectangle(card_left, card_top, card_right - card_left, card_bottom - card_top)

    rl.draw_rectangle_rounded(rl.Rectangle(card.x - 3, card.y - 3, card.width + 6, card.height + 6),
                              0.16, 12, rl.Color(86, 235, 219, 30))
    rl.draw_rectangle_rounded(card, 0.16, 12, rl.Color(0, 0, 0, 96))
    rl.draw_rectangle_rounded_lines_ex(card, 0.16, 12, 2, rl.Color(255, 255, 255, 55))
    stripe_width = max(3, round(radius * 0.028))
    stripe = rl.Rectangle(card.x + max(6, round(pad_x * 0.35)), card.y + pad_y * 0.6,
                          stripe_width, card.height - pad_y * 1.2)
    rl.draw_rectangle_rounded(stripe, 1.0, 8, rl.Color(86, 235, 219, 190))

    # Header
    self._draw_text("LIVE", content_left, header_y, header_size, accent_color, shadow_color)
    rl.draw_circle(int(content_left - header_size * 0.55), int(header_y + header_size * 0.5),
                   max(2, round(header_size * 0.18)), accent_color)

    # Live angles
    for index, (label, text) in enumerate(zip(labels, value_texts, strict=True)):
      y = bottom_row_y - (len(labels) - 1 - index) * row_spacing
      self._draw_text(label, content_left, y + (value_size - label_size), label_size, label_color, shadow_color)
      value_x = x_right - measure_text_cached(self._font, text, value_size).x
      self._draw_text(text, value_x, y, value_size, text_color, shadow_color)

    # Separator + installation angles
    rl.draw_line_ex(rl.Vector2(content_left, separator_y), rl.Vector2(x_right, separator_y),
                    1, rl.Color(86, 235, 219, 70))
    inst_x = x_right - inst_total
    self._draw_text(inst_label, inst_x, install_y, small_size, accent_color, shadow_color)
    self._draw_text(inst_values, inst_x + inst_label_width + inst_gap, install_y, small_size, dim_color, shadow_color)

    # Remaining yaw margin to the calibration validity limit
    if margin is None:
      margin_color = dim_color
    elif margin < 0.25:
      margin_color = rl.Color(255, 96, 96, 255)
    elif margin < 1.0:
      margin_color = rl.Color(255, 190, 70, 255)
    else:
      margin_color = accent_color
    self._draw_text(margin_label, content_left, margin_y, small_size, dim_color, shadow_color)
    self._draw_text(margin_value, x_right - margin_value_width, margin_y, small_size, margin_color, shadow_color)

  @staticmethod
  def _yaw_margin(install_rpy: list[float] | None) -> float | None:
    if install_rpy is None:
      return None
    install = np.asarray(install_rpy, dtype=float)
    if install.size != 3 or not np.isfinite(install).all():
      return None
    return math.degrees(float(YAW_LIMITS[1])) - abs(math.degrees(float(install[2])))

  def _install_values(self, install_rpy: list[float] | None) -> str:
    if install_rpy is not None:
      install = np.asarray(install_rpy, dtype=float)
      if install.size == 3 and np.isfinite(install).all():
        return f"P {math.degrees(install[1]):+.1f}°   Y {math.degrees(install[2]):+.1f}°   R {math.degrees(install[0]):+.1f}°"
    return "P --   Y --   R --"

  @classmethod
  def _cardinal(cls, heading_deg: float) -> str:
    return cls.CARDINALS[int((heading_deg % 360.0) / 45.0 + 0.5) % 8]

  def _draw_text(self, text: str, x: float, y: float, size: int, color: rl.Color, shadow_color: rl.Color) -> None:
    shadow_offset = max(1, round(size * 0.06))
    rl.draw_text_ex(self._font, text, rl.Vector2(x + shadow_offset, y + shadow_offset), size, 0, shadow_color)
    rl.draw_text_ex(self._font, text, rl.Vector2(x, y), size, 0, color)

  def _draw_text_centered(self, text: str, center: rl.Vector2, size: int, color: rl.Color,
                          shadow_color: rl.Color) -> None:
    text_size = measure_text_cached(self._font, text, size)
    position = rl.Vector2(center.x - text_size.x / 2, center.y - text_size.y / 2)
    shadow_offset = max(1, round(size * 0.06))
    rl.draw_text_ex(self._font, text, rl.Vector2(position.x + shadow_offset, position.y + shadow_offset),
                    size, 0, shadow_color)
    rl.draw_text_ex(self._font, text, position, size, 0, color)
