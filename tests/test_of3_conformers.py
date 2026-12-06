"""OpenBind conformers retain translation augmentation without changing chemistry."""

import numpy as np

from alphafold3.model.pipeline import of3_features


def test_conformer_shifts_are_rigid_masked_and_reproducible():
  positions = np.array([[[0., 0., 0.], [2., 0., 0.], [9., 9., 9.]],
                        [[0., 1., 0.], [0., 3., 0.], [9., 9., 9.]]])
  mask = np.array([[True, True, False], [True, True, False]])
  outputs = []
  for _ in range(2):
    batch = {'ref_pos': positions.copy(), 'ref_mask': mask,
             'ref_space_uid': np.array([[0, 0, 0], [1, 1, 1]])}
    of3_features._centre_conformers(batch)
    centered = batch['ref_pos'].copy()
    of3_features._translate_conformers(batch)
    result = batch['ref_pos']
    np.testing.assert_array_equal(result[~mask], 0)
    np.testing.assert_allclose(result[:, 1] - result[:, 0],
                               centered[:, 1] - centered[:, 0], atol=1e-6)
    shifts = result[:, :2].mean(axis=1)
    assert np.all(np.linalg.norm(shifts, axis=1) > 0)
    assert not np.array_equal(shifts[0], shifts[1])
    outputs.append(result)
  np.testing.assert_array_equal(*outputs)
