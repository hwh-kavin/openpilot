import math

import numpy as np
import pyray as rl

from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached


class AngleCompass:
  """Transparent calibration overlay: yaw compass plus pitch/yaw/roll readout."""

  RADIUS_RATIO = 0.08
  MIN_RADIUS = 32.0
  MAX_RADIUS = 84.0
  LEFT_MARGIN = 18
  DEFAULT_BOTTOM_MARGIN = 70.0  # leaves room for bottom-edge controls

  def __init__(self):
    self._font = gui_app.font(FontWeight.MEDIUM)

  def render(self, rect: rl.Rectangle, rpy: list[float], left_margin: float = 0.0,
             bottom_margin: float = DEFAULT_BOTTOM_MARGIN) -> None:
    angles = np.asarray(rpy, dtype=float)
    if angles.size != 3 or not np.isfinite(angles).all():
      return

    radius = float(np.clip(rect.height * self.RADIUS_RATIO, self.MIN_RADIUS, self.MAX_RADIUS))
    center_x = rect.x + left_margin + radius + self.LEFT_MARGIN
    center_y = rect.y + rect.height - radius - bottom_margin

    ring_color = rl.Color(255, 255, 255, 140)
    tick_color = rl.Color(255, 255, 255, 180)
    needle_color = rl.Color(74, 220, 205, 220)
    text_color = rl.Color(255, 255, 255, 215)
    shadow_color = rl.Color(0, 0, 0, 130)
    tick_width = max(2, round(radius * 0.025))

    rl.draw_circle_lines(int(center_x), int(center_y), radius, ring_color)
    for degrees in range(0, 360, 30):
      angle = math.radians(degrees)
      tick_length = radius * (0.16 if degrees % 90 == 0 else 0.08)
      inner_radius = radius - max(3.0, tick_length)
      outer_radius = radius - 3
      start = rl.Vector2(center_x + math.sin(angle) * inner_radius,
                         center_y - math.cos(angle) * inner_radius)
      end = rl.Vector2(center_x + math.sin(angle) * outer_radius,
                       center_y - math.cos(angle) * outer_radius)
      rl.draw_line_ex(start, end, tick_width, tick_color)

    yaw = float(angles[2])
    # Positive yaw means the device is pointed left (see the device settings description)
    needle_radius = radius - 0.15 * radius
    needle_tip = rl.Vector2(center_x - math.sin(yaw) * needle_radius,
                            center_y - math.cos(yaw) * needle_radius)
    rl.draw_line_ex(rl.Vector2(center_x, center_y), needle_tip, max(3, round(radius * 0.04)), needle_color)
    rl.draw_circle(int(center_x), int(center_y), max(3, round(radius * 0.045)), needle_color)

    labels = ("PITCH", "YAW", "ROLL")
    values = (angles[1], angles[2], angles[0])
    label_size = max(12, round(radius * 0.30))
    value_size = max(14, round(radius * 0.42))
    row_spacing = round(max(label_size, value_size) * 1.35)
    label_width = max(measure_text_cached(self._font, label, label_size).x for label in labels)
    text_x = center_x + radius + max(12, round(radius * 0.16))
    value_x = text_x + label_width + max(6, round(radius * 0.08))
    first_y = round(center_y - (2 * row_spacing + value_size) / 2)

    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
      y = first_y + index * row_spacing
      self._draw_text(label, text_x, y, label_size, tick_color, shadow_color)
      self._draw_text(f"{math.degrees(float(value)):+.1f}°", value_x, y, value_size, text_color, shadow_color)

  def _draw_text(self, text: str, x: float, y: float, size: int, color: rl.Color, shadow_color: rl.Color) -> None:
    shadow_offset = max(1, round(size * 0.06))
    rl.draw_text_ex(self._font, text, rl.Vector2(x + shadow_offset, y + shadow_offset), size, 0, shadow_color)
    rl.draw_text_ex(self._font, text, rl.Vector2(x, y), size, 0, color)
