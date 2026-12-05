"""CPU tests for optional Tokamax cache persistence; no model weights needed."""

import pathlib
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import jax
import numpy as np
import run_alphafold
import tokamax
from tokamax._src import benchmarking
from tokamax._src.autotuning import autotuner
from tokamax._src.ops.normalization import pallas_triton


class AutotuneCacheTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not flags.FLAGS.is_parsed():
      flags.FLAGS(['test'])
    self.directory = pathlib.Path(self.create_tempdir().full_path)
    self.enter_context(flagsaver.flagsaver(cache_dir=str(self.directory)))
    self.path = self.directory / 'tokamax_autotune.json'
    self.config = pallas_triton.Config(block_m=1, block_n=64, num_warps=4)
    self.bound = pallas_triton.PallasTritonNormalization().bind(
        jax.ShapeDtypeStruct((1, 64), np.float32), None, None
    )

  def tuning_result(self, *, failed_benchmark=False):
    data = {self.config: benchmarking.BenchmarkData(
        compile_time_ms=1.0, lower_time_ms=1.0,
        evaluation_times_ms=(1.0,), metadata={},
    )}
    if failed_benchmark:
      data[pallas_triton.Config(block_m=2, block_n=64, num_warps=4)] = (
          jax.errors.JaxRuntimeError('RESOURCE_EXHAUSTED: shared memory limit')
      )
    return tokamax.AutotuningResult(
        jax.devices()[0].device_kind,
        ((self.bound, autotuner.AutotuningData(data)),),
    )

  def runner(self):
    runner = run_alphafold.ModelRunner(
        config=None, device=jax.devices()[0], model_dir=str(self.directory)
    )
    runner.__dict__['_model'] = mock.Mock(return_value={'sentinel': np.ones(1)})
    runner.__dict__['model_params'] = {
        '__meta__': {'__identifier__': np.array([1], dtype=np.uint8)}
    }
    return runner

  def infer(self, runner):
    result = runner.run_inference({}, jax.random.PRNGKey(0))
    np.testing.assert_array_equal(result['sentinel'], np.ones(1))
    runner._model.assert_called_once()

  @parameterized.parameters('', '{', '{}')
  def test_invalid_cache_is_ignored_without_deleting_it(self, contents):
    self.path.write_text(contents)
    with self.assertLogs(level='WARNING'):
      self.assertIsNone(self.runner()._autotune_result)
    self.assertEqual(self.path.read_text(), contents)

  @parameterized.parameters(False, True)
  def test_failed_serialization_preserves_cache_and_in_memory_tuning(self, exists):
    runner = self.runner()
    # A different worker may have saved a cache since this runner was created.
    original = self.tuning_result().dumps()
    if exists:
      self.path.write_text(original)
    tuning = self.tuning_result(failed_benchmark=True)
    with mock.patch.object(tokamax, 'autotune', return_value=tuning):
      with self.assertLogs(level='WARNING'):
        self.infer(runner)
    self.assertIs(runner._autotune_result, tuning)
    with tuning:
      self.assertIs(self.bound.cached_autotuning_data, tuning.data[0][1])
      self.assertEqual(self.bound.cached_autotuning_data.fastest_config, self.config)
    if exists:
      self.assertEqual(self.path.read_text(), original)
      self.assertIsNotNone(self.runner()._autotune_result)
    else:
      self.assertFalse(self.path.exists())
      self.assertIsNone(self.runner()._autotune_result)

  def test_successful_cache_roundtrip(self):
    runner = self.runner()
    tuning = self.tuning_result()
    with mock.patch.object(tokamax, 'autotune', return_value=tuning):
      self.infer(runner)
    self.assertEqual(self.runner()._autotune_result.dumps(), tuning.dumps())
    self.assertEqual(list(self.directory.iterdir()), [self.path])

  def test_failed_replace_preserves_existing_cache_and_cleans_tempfile(self):
    runner = self.runner()
    self.path.write_text('existing cache')
    tuning = self.tuning_result()
    with mock.patch.object(tokamax, 'autotune', return_value=tuning):
      with mock.patch.object(run_alphafold.os, 'replace', side_effect=OSError('disk')):
        with self.assertLogs(level='WARNING'):
          self.infer(runner)
    self.assertEqual(self.path.read_text(), 'existing cache')
    self.assertEqual(list(self.directory.iterdir()), [self.path])

  def test_failed_autotuning_still_runs_model(self):
    runner = self.runner()
    with mock.patch.object(tokamax, 'autotune', side_effect=RuntimeError('MLIR')):
      with self.assertLogs(level='WARNING'):
        self.infer(runner)
    self.assertIsNone(runner._autotune_result)
    self.assertFalse(self.path.exists())

  def test_disabled_cache_does_not_autotune(self):
    with flagsaver.flagsaver(cache_dir=''):
      with mock.patch.object(tokamax, 'autotune') as autotune:
        self.infer(self.runner())
    autotune.assert_not_called()


if __name__ == '__main__':
  absltest.main()
