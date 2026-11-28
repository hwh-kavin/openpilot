import math

import numpy as np
import pyray as rl

from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached


class AngleCompass:
  """Bottom-left heading ring with attitude ball, bottom-right live and installation angles."""

  RADIUS_RATIO = 0.12
  MIN_RADIUS = 56.0
  MAX_RADIUS = 132.0
  LEFT_MARGIN = 18
  RIGHT_MARGIN = 24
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
    center_y = rect.y + rect.height - radius - bottom_margin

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
    ring_color = rl.Color(255, 255, 255, 120)
    tick_color = rl.Color(255, 255, 255, 170)
    accent_color = rl.Color(74, 220, 205, 220)
    horizon_color = rl.Color(255, 255, 255, 200)
    ladder_color = rl.Color(255, 255, 255, 120)
    shadow_color = rl.Color(0, 0, 0, 130)

    # Compass ring: ticks and cardinal letters rotate with the heading, N points to north
    tick_width = max(2, round(radius * 0.022))
    for degrees in range(0, 360, 15):
      angle = math.radians(degrees - heading_deg)
      major = degrees % 90 == 0
      tick_length = radius * (0.14 if major else 0.07)
      inner_radius = radius - max(3.0, tick_length)
      outer_radius = radius - 2
      start = rl.Vector2(center_x + math.sin(angle) * inner_radius,
                         center_y - math.cos(angle) * inner_radius)
      end = rl.Vector2(center_x + math.sin(angle) * outer_radius,
                       center_y - math.cos(angle) * outer_radius)
      rl.draw_line_ex(start, end, tick_width, tick_color)

    rl.draw_circle_lines(int(center_x), int(center_y), radius, ring_color)

    label_radius = radius * 0.78
    label_size = max(12, round(radius * 0.15))
    for index in range(0, 8, 2):
      label = self.CARDINALS[index]
      angle = math.radians(index * 45 - heading_deg)
      position = rl.Vector2(center_x + math.sin(angle) * label_radius,
                            center_y - math.cos(angle) * label_radius)
      self._draw_text_centered(label, position, label_size, accent_color if label == "N" else tick_color, shadow_color)

    # Gyro attitude ball
    ball_radius = radius * self.BALL_RATIO
    center = rl.Vector2(center_x, center_y)
    rl.draw_circle_gradient(int(center_x), int(center_y), float(ball_radius),
                            rl.Color(30, 44, 52, 190), rl.Color(5, 10, 14, 190))
    ball_highlight = rl.Vector2(center_x - ball_radius * 0.3, center_y - ball_radius * 0.35)
    rl.draw_circle(int(ball_highlight.x), int(ball_highlight.y), int(ball_radius * 0.34), rl.Color(255, 255, 255, 16))
    rl.draw_circle_lines(int(center_x), int(center_y), ball_radius, ring_color)

    px_per_deg = ball_radius / self.PITCH_SCALE_DEG
    pitch_offset = float(np.clip(math.degrees(pitch_rad) * px_per_deg, -ball_radius * 0.94, ball_radius * 0.94))
    theta = -roll_rad
    horizon_dir = rl.Vector2(math.cos(theta), math.sin(theta))
    normal = rl.Vector2(-math.sin(theta), math.cos(theta))

    ladder_width = max(1, round(radius * 0.012))
    for ladder_deg in (-20, -10, 10, 20):
      self._draw_chord(center, horizon_dir, normal, ball_radius, pitch_offset - ladder_deg * px_per_deg,
                       ladder_color, ladder_width, 0.55)
    self._draw_chord(center, horizon_dir, normal, ball_radius, pitch_offset, horizon_color,
                     max(2, round(radius * 0.025)), 0.97)

    # Fixed aircraft symbol
    symbol_width = max(2, round(radius * 0.03))
    wing, gap = ball_radius * 0.44, ball_radius * 0.16
    rl.draw_line_ex(rl.Vector2(center_x - wing, center_y), rl.Vector2(center_x - gap, center_y), symbol_width, accent_color)
    rl.draw_line_ex(rl.Vector2(center_x + gap, center_y), rl.Vector2(center_x + wing, center_y), symbol_width, accent_color)
    rl.draw_circle(int(center_x), int(center_y), max(3, round(radius * 0.025)), accent_color)

    # Fixed heading marker at the top of the ring
    marker_width = max(6.0, radius * 0.09)
    rl.draw_triangle(rl.Vector2(center_x, center_y - radius + 4),
                     rl.Vector2(center_x - marker_width, center_y - radius - marker_width * 1.2),
                     rl.Vector2(center_x + marker_width, center_y - radius - marker_width * 1.2),
                     accent_color)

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
    shadow_color = rl.Color(0, 0, 0, 130)
    self._draw_text(text, x, y, text_size, rl.Color(255, 255, 255, 220), shadow_color)
    self._draw_text(source, x + text_width + gap, y + text_size - source_size, source_size,
                    rl.Color(255, 255, 255, 150), shadow_color)

  def _draw_angles(self, rect: rl.Rectangle, radius: float, angles: np.ndarray,
                   install_rpy: list[float] | None, bottom_margin: float) -> None:
    label_color = rl.Color(255, 255, 255, 180)
    text_color = rl.Color(255, 255, 255, 215)
    dim_color = rl.Color(255, 255, 255, 150)
    shadow_color = rl.Color(0, 0, 0, 130)

    labels = ("PITCH", "YAW", "ROLL")
    value_texts = [f"{math.degrees(float(value)):+.1f}°" for value in (angles[1], angles[2], angles[0])]

    label_size = max(13, round(radius * 0.30))
    value_size = max(16, round(radius * 0.44))
    small_size = max(11, round(radius * 0.22))
    row_spacing = round(max(label_size, value_size) * 1.30)

    x_right = rect.x + rect.width - self.RIGHT_MARGIN
    y_bottom = rect.y + rect.height - bottom_margin

    label_width = max(measure_text_cached(self._font, label, label_size).x for label in labels)
    value_width = max(measure_text_cached(self._font, text, value_size).x for text in value_texts)
    gap = max(8, round(radius * 0.12))
    label_x = x_right - value_width - gap - label_width

    install_text = self._install_text(install_rpy)
    install_y = y_bottom - small_size
    install_width = measure_text_cached(self._font, install_text, small_size).x
    self._draw_text(install_text, x_right - install_width, install_y, small_size, dim_color, shadow_color)

    separator_y = install_y - round(small_size * 0.55)
    rl.draw_line_ex(rl.Vector2(label_x, separator_y), rl.Vector2(x_right, separator_y), 1, rl.Color(255, 255, 255, 70))

    bottom_row_y = separator_y - round(small_size * 0.55) - value_size
    for index, (label, text) in enumerate(zip(labels, value_texts, strict=True)):
      y = bottom_row_y - (len(labels) - 1 - index) * row_spacing
      self._draw_text(label, label_x, y + (value_size - label_size), label_size, label_color, shadow_color)
      value_x = x_right - measure_text_cached(self._font, text, value_size).x
      self._draw_text(text, value_x, y, value_size, text_color, shadow_color)

  def _install_text(self, install_rpy: list[float] | None) -> str:
    if install_rpy is not None:
      install = np.asarray(install_rpy, dtype=float)
      if install.size == 3 and np.isfinite(install).all():
        return f"INST  P {math.degrees(install[1]):+.1f}°   Y {math.degrees(install[2]):+.1f}°   R {math.degrees(install[0]):+.1f}°"
    return "INST  P --   Y --   R --"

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
