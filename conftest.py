import contextlib
import gc
import os
import shutil
import tempfile
import pytest

from openpilot.common.prefix import OpenpilotPrefix
from openpilot.system.manager import manager
from openpilot.system.hardware import PC, TICI, HARDWARE

# On a device Paths.log_root() is /data/media/0/realdata. Tests that exercise the deleter would
# otherwise delete real routes (and tests that write segments would pollute them). Keep test data
# in a scratch directory; an explicitly set LOG_ROOT still wins. Prefer /data/tmp so the deleter
# tests get a filesystem with xattr support.
_test_log_root = None
if not PC and "LOG_ROOT" not in os.environ:
  _test_log_root = tempfile.mkdtemp(prefix="openpilot_test_realdata_",
                                    dir="/data/tmp" if os.path.isdir("/data/tmp") else None)
  os.environ["LOG_ROOT"] = _test_log_root


def pytest_sessionfinish(session, exitstatus):
  if _test_log_root is not None:
    shutil.rmtree(_test_log_root, ignore_errors=True)

# these are heavy CI-only tests, invoked explicitly in .github/workflows/tests.yaml
collect_ignore = [
  "selfdrive/test/process_replay/test_processes.py",
  "selfdrive/test/process_replay/test_regen.py",
  # tinygrad JIT has process-global state. Other test files import modeld → tinygrad,
  # which corrupts JIT captures for test_warp.py in the same process. Run separately in CI.
  "sunnypilot/modeld_v2/tests/test_warp.py",
]
collect_ignore_glob = [
  "selfdrive/debug/*.py",
]


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtest_call(item):
  # ensure we run as a hook after capturemanager's
  if item.get_closest_marker("nocapture") is not None:
    capmanager = item.config.pluginmanager.getplugin("capturemanager")
    with capmanager.global_and_fixture_disabled():
      yield
  else:
    yield


@contextlib.contextmanager
def clean_env():
  starting_env = dict(os.environ)
  yield
  os.environ.clear()
  os.environ.update(starting_env)


@pytest.fixture(scope="function", autouse=True)
def openpilot_function_fixture(request):
  with clean_env():
    # setup a clean environment for each test
    with OpenpilotPrefix(shared_download_cache=request.node.get_closest_marker("shared_download_cache") is not None) as prefix:
      prefix = os.environ["OPENPILOT_PREFIX"]

      # keep the per-test isolation on device, where Paths.log_root() ignores OPENPILOT_PREFIX
      if _test_log_root is not None:
        log_root = os.path.join(_test_log_root, prefix)
        os.makedirs(log_root, exist_ok=True)
        os.environ["LOG_ROOT"] = log_root

      yield

      # ensure the test doesn't change the prefix
      assert "OPENPILOT_PREFIX" in os.environ and prefix == os.environ["OPENPILOT_PREFIX"]

    # cleanup any started processes
    manager.manager_cleanup()

    # some processes disable gc for performance, re-enable here
    if not gc.isenabled():
      gc.enable()
      gc.collect()

# If you use setUpClass, the environment variables won't be cleared properly,
# so we need to hook both the function and class pytest fixtures
@pytest.fixture(scope="class", autouse=True)
def openpilot_class_fixture():
  with clean_env():
    yield


@pytest.fixture(scope="function")
def tici_setup_fixture(request, openpilot_function_fixture):
  """Ensure a consistent state for tests on-device. Needs the openpilot function fixture to run first."""
  if 'skip_tici_setup' in request.keywords:
    return
  HARDWARE.initialize_hardware()
  HARDWARE.set_power_save(False)
  os.system("pkill -9 -f athena")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
  skipper = pytest.mark.skip(reason="Skipping tici test on PC")
  for item in items:
    if "tici" in item.keywords:
      if not TICI:
        item.add_marker(skipper)
      else:
        item.fixturenames.append('tici_setup_fixture')

    if "xdist_group_class_property" in item.keywords:
      class_property_name = item.get_closest_marker('xdist_group_class_property').args[0]
      class_property_value = getattr(item.cls, class_property_name)
      item.add_marker(pytest.mark.xdist_group(class_property_value))
