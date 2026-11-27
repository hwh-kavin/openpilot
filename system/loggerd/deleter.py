#!/usr/bin/env python3
import os
import time
import shutil
import threading
from pathlib import Path
from openpilot.system.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from openpilot.system.loggerd.config import PATH_DICT, get_available_bytes, get_available_percent
from openpilot.system.loggerd.uploader import listdir_by_creation
from openpilot.system.loggerd.xattr_cache import getxattr

MIN_BYTES = 5 * 1024 * 1024 * 1024
MIN_BYTES_FLOOR = 2 * 1024 * 1024 * 1024
MIN_PERCENT = 10
# last resort: if only this much is left, delete even from the route being recorded
CRITICAL_BYTES = 1 * 1024 * 1024 * 1024


def min_bytes_for(path_type: str = "internal") -> int:
  """Space floor for this partition.

  A fixed 5 GiB floor is reasonable on a 128 GiB device, but on a small /data partition it sits just
  below the free space all the time, so the deleter runs constantly. Fall back to ~10% of the
  partition (never below 2 GiB) when 5 GiB is more than that.
  """
  try:
    statvfs = os.statvfs(PATH_DICT[path_type])
    total = statvfs.f_blocks * statvfs.f_frsize
  except (OSError, KeyError):
    return MIN_BYTES
  return min(MIN_BYTES, max(int(total * MIN_PERCENT / 100), MIN_BYTES_FLOOR))

DELETE_LAST = ['boot', 'crash']

PRESERVE_ATTR_NAME = 'user.preserve'
PRESERVE_ATTR_VALUE = b'1'
PRESERVE_COUNT = 5


def has_preserve_xattr(d: str) -> bool:
  return getxattr(os.path.join(Paths.log_root(), d), PRESERVE_ATTR_NAME) == PRESERVE_ATTR_VALUE


def get_active_routes(dirs_by_creation: list[str]) -> set[str]:
  """Routes that still have a segment being written (rlog.lock)."""
  active = set()
  for d in dirs_by_creation:
    try:
      names = os.listdir(os.path.join(Paths.log_root(), d))
    except OSError:
      continue
    if any(name.endswith(".lock") for name in names):
      route, sep, _ = d.rpartition("--")
      if sep:
        active.add(route)
  return active


def get_preserved_segments(dirs_by_creation: list[str]) -> set[str]:
  # skip deleting most recent N preserved segments (and their prior segment)
  preserved = set()
  for n, d in enumerate(filter(has_preserve_xattr, reversed(dirs_by_creation))):
    if n == PRESERVE_COUNT:
      break
    date_str, _, seg_str = d.rpartition("--")

    # ignore non-segment directories
    if not date_str:
      continue
    try:
      seg_num = int(seg_str)
    except ValueError:
      continue

    # preserve segment and two prior
    for _seg_num in range(max(0, seg_num - 2), seg_num + 1):
      preserved.add(f"{date_str}--{_seg_num}")

  return preserved


def deleter_thread(exit_event: threading.Event):
  while not exit_event.is_set():
    min_bytes = min_bytes_for()
    out_of_bytes = get_available_bytes(default=min_bytes + 1) < min_bytes
    out_of_percent = get_available_percent(default=MIN_PERCENT + 1) < MIN_PERCENT

    if out_of_percent or out_of_bytes:
      dirs = listdir_by_creation(Paths.log_root())
      preserved_dirs = get_preserved_segments(dirs)
      active_routes = get_active_routes(dirs)
      # only sacrifice the ongoing route when the alternative is a full disk
      critical = get_available_bytes(default=CRITICAL_BYTES + 1) < CRITICAL_BYTES
      deleted = False

      # remove the earliest directory we can; never touch the route currently being recorded
      for delete_dir in sorted(dirs, key=lambda d: (d in DELETE_LAST, d in preserved_dirs,
                                                    d.rpartition("--")[0] in active_routes)):
        delete_path = os.path.join(Paths.log_root(), delete_dir)

        if delete_dir.rpartition("--")[0] in active_routes and not critical:
          continue

        if any(name.endswith(".lock") for name in os.listdir(delete_path)):
          continue

        if Path(Paths.log_root_external()).is_mount():
          min_bytes_external = min_bytes_for("external")
          out_of_bytes_external = get_available_bytes(default=min_bytes_external + 1, path_type="external") < min_bytes_external
          out_of_percent_external = get_available_percent(default=MIN_PERCENT + 1, path_type="external") < MIN_PERCENT

          if out_of_percent_external or out_of_bytes_external:
            dirs_external = listdir_by_creation(Paths.log_root_external())

            # remove the earliest external directory we can
            for delete_dir_external in sorted(dirs_external):
              delete_path_external = os.path.join(Paths.log_root_external(), delete_dir_external)
              try:
                cloudlog.warning(f"deleting {delete_path_external}")
                shutil.rmtree(delete_path_external)
                deleted = True
                break
              except OSError:
                cloudlog.exception(f"issue deleting {delete_path_external}")

          # move directory from internal to external
          path_external = os.path.join(Paths.log_root_external(), delete_dir)
          try:
            cloudlog.warning(f"moving {delete_path} to {path_external}")
            start = time.monotonic()
            shutil.move(delete_path, path_external)
            cloudlog.warning(f"moved {delete_path} to {path_external} in {time.monotonic() - start:.2f}s")
            deleted = True
            break
          except Exception:
            cloudlog.error(f"issue moving {delete_path} to {path_external}")
            try:
              cloudlog.warning(f"deleting {delete_path}")
              shutil.rmtree(delete_path)
              deleted = True
              break
            except OSError:
              cloudlog.exception(f"issue deleting {delete_path}")
          continue

        try:
          cloudlog.info(f"deleting {delete_path}")
          shutil.rmtree(delete_path)
          deleted = True
          break
        except OSError:
          cloudlog.exception(f"issue deleting {delete_path}")
      exit_event.wait(.1 if deleted else 5)
    else:
      exit_event.wait(30)


def main():
  deleter_thread(threading.Event())


if __name__ == "__main__":
  main()
