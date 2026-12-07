# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""The main featurizer."""

import bisect
from collections.abc import Mapping, Sequence
import datetime
import itertools

from absl import logging
from alphafold3 import structure
from alphafold3.common import base_config
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.constants import mmcif_names
from alphafold3.constants import residue_names
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model import feat_batch
from alphafold3.model import features
from alphafold3.model.pipeline import inter_chain_bonds
from alphafold3.model.pipeline import of3_features
from alphafold3.model.pipeline import structure_cleaning
from alphafold3.structure import chemical_components as struc_chem_comps
import numpy as np


_DETERMINISTIC_FRAMES_RANDOM_SEED = 12312837


def _without_linear_polymer_backbone_bonds(
    struct: structure.Structure,
    bond_layout: atom_layout.AtomLayout,
    *,
    flatten_non_standard_residues: bool,
    of3_weights: bool = False,
) -> atom_layout.AtomLayout:
  """Remove sequence-adjacent backbone links from explicit crosslink features.

  Deposited structures can enumerate every peptide or phosphodiester bond.
  Those links are already represented by sequence adjacency for single-token
  residues and must not be fed through the ligand-bond channel. AF3 keeps
  atomized modified-residue backbones explicit, while OF3 represents every
  sequence-adjacent backbone link implicitly. Non-adjacent crosslinks remain
  explicit for both weight families.
  """
  if not bond_layout.atom_name.size:
    return bond_layout
  if bond_layout.res_name is None:
    raise ValueError('Polymer bond layout must carry residue names')

  residue_positions = {
      (chain_id, int(res_id)): position
      for chain_id, res_ids in struct.chain_res_ids(
          include_missing_residues=True
      ).items()
      for position, res_id in enumerate(res_ids)
  }
  keep = np.ones(bond_layout.atom_name.shape[0], dtype=bool)
  peptide_types = set(mmcif_names.PEPTIDE_CHAIN_TYPES)
  nucleic_types = {
      *mmcif_names.NUCLEIC_ACID_CHAIN_TYPES,
      mmcif_names.OTHER_CHAIN,
  }
  for index in range(bond_layout.atom_name.shape[0]):
    chain_a, chain_b = bond_layout.chain_id[index]
    if chain_a != chain_b:
      continue
    position_a = residue_positions.get(
        (chain_a, int(bond_layout.res_id[index, 0]))
    )
    position_b = residue_positions.get(
        (chain_b, int(bond_layout.res_id[index, 1]))
    )
    if position_a is None or position_b is None:
      raise ValueError('Polymer bond endpoint is absent from residue numbering')
    if abs(position_a - position_b) != 1:
      continue

    atom_a, atom_b = bond_layout.atom_name[index]
    res_name_a, res_name_b = bond_layout.res_name[index]
    chain_types = set(bond_layout.chain_type[index])
    residue_by_atom = {atom_a: position_a, atom_b: position_b}
    peptide_backbone_is_implicit = (
        of3_weights
        or not flatten_non_standard_residues
        or all(
            res_name in residue_names.PROTEIN_TYPES_WITH_UNKNOWN
            or res_name == residue_names.MSE
            for res_name in (res_name_a, res_name_b)
        )
    )
    nucleic_backbone_is_implicit = (
        of3_weights
        or not flatten_non_standard_residues
        or all(
            res_name in residue_names.NUCLEIC_TYPES_WITH_2_UNKS
            for res_name in (res_name_a, res_name_b)
        )
    )
    is_linear_peptide = (
        chain_types <= peptide_types
        and {atom_a, atom_b} == {'C', 'N'}
        and residue_by_atom['N'] == residue_by_atom['C'] + 1
        and peptide_backbone_is_implicit
    )
    is_linear_nucleic = (
        chain_types <= nucleic_types
        and {atom_a, atom_b} == {"O3'", 'P'}
        and residue_by_atom['P'] == residue_by_atom["O3'"] + 1
        and nucleic_backbone_is_implicit
    )
    if is_linear_peptide or is_linear_nucleic:
      keep[index] = False
  return bond_layout[keep]


def calculate_bucket_size(
    num_tokens: int, buckets: Sequence[int] | None
) -> int:
  """Calculates the bucket size to pad the data to."""
  if buckets is None:
    return num_tokens

  if not buckets:
    raise ValueError('Buckets must be non-empty.')

  if not all(prev < curr for prev, curr in itertools.pairwise(buckets)):
    raise ValueError(
        f'Buckets must be in strictly increasing order. Got {buckets=}.'
    )

  bucket_idx = bisect.bisect_left(buckets, num_tokens)

  if bucket_idx == len(buckets):
    logging.warning(
        'Creating a new bucket of size %d since the input has more tokens than'
        ' the largest bucket size %d. This may trigger a re-compilation of the'
        ' model. Consider additional large bucket sizes to avoid excessive'
        ' re-compilation.',
        num_tokens,
        buckets[-1],
    )
    return num_tokens

  return buckets[bucket_idx]


class NanDataError(Exception):
  """Raised if the data pipeline produces data containing nans."""


class TotalNumResOutOfRangeError(Exception):
  """Raised if total number of residues for all chains outside allowed range."""


class MmcifNumChainsError(Exception):
  """Raised if the mmcif file contains too many / too few chains."""


class WholePdbPipeline:
  """Processes an entire mmcif entity and merges the content."""

  class Config(base_config.BaseConfig):
    """Configuration object for `WholePdbPipeline`.

    Properties:
      max_atoms_per_token: number of atom slots in one token (was called
        num_dense, and semi-hardcoded to 24 before)
      pad_num_chains: Size to pad NUM_CHAINS feature dimensions to, only for
        protein chains.
      buckets: Bucket sizes to pad the data to, to avoid excessive
        re-compilation of the model. If None, calculate the appropriate bucket
        size from the number of tokens. If not None, must be a sequence of at
        least one integer, in strictly increasing order. Will raise an error if
        the number of tokens is more than the largest bucket size.
      max_total_residues: Any mmCIF with more total residues will be rejected.
        If none, then no limit is applied.
      min_total_residues: Any mmCIF with less total residues will be rejected.
      msa_crop_size: Maximum size of MSA to take across all chains.
      max_template_date: Optional max template date to prevent data leakage in
        validation.
      ref_max_modified_date: Optional maximum date that controls whether to
        allow use of model coordinates for a chemical component from the CCD if
        RDKit conformer generation fails and the component does not have ideal
        coordinates set. Only for components that have been released before this
        date the model coordinates can be used as a fallback.
      max_templates: The maximum number of templates to send through the network
        set to 0 to switch off templates.
      max_paired_sequence_per_species: The maximum number of sequences per
        species that will be used for MSA pairing.
      drop_ligand_leaving_atoms: Flag for handling leaving atoms for ligands.
      average_num_atoms_per_token: Target average number of atoms per token to
        compute the padding size for flat atoms.
      atom_cross_att_queries_subset_size: queries subset size in atom cross
        attention
      atom_cross_att_keys_subset_size: keys subset size in atom cross attention
      flatten_non_standard_residues: Whether to expand non-standard polymer
        residues into flat-atom format.
      deterministic_frames: Whether to use fixed-seed reference positions to
        construct deterministic frames.
      resolve_msa_overlaps: Whether to deduplicate unpaired MSA against paired
        MSA. The default behaviour matches the method described in the AlphaFold
        3 paper. Set this to false if providing custom paired MSA using the
        unpaired MSA field to keep it exactly as is as deduplication against
        the paired MSA could break the manually crafted pairing between MSA
        sequences.
      fix_standalone_glycans: AlphaFold 3 model training and evaluation filtered
        out leaving atoms from glycan ligands even if they were not bonded to
        anything ("standalone" glycans). Setting this flag to True fixes this
        undesirable behavior, but moves away from the regime where AlphaFold 3
        was trained and evaluated. This has only an effect if
        drop_ligand_leaving_atoms is True.
    """

    max_atoms_per_token: int = 24
    pad_num_chains: int = 1000
    buckets: list[int] | None = None
    max_total_residues: int | None = None
    min_total_residues: int | None = None
    msa_crop_size: int = 16384
    max_template_date: datetime.date | None = None
    ref_max_modified_date: datetime.date | None = None
    max_templates: int = 4
    max_paired_sequence_per_species: int = 600
    drop_ligand_leaving_atoms: bool = True
    average_num_atoms_per_token: int = 24
    atom_cross_att_queries_subset_size: int = 32
    atom_cross_att_keys_subset_size: int = 128
    flatten_non_standard_residues: bool = True
    deterministic_frames: bool = True
    conformer_max_iterations: int | None = None
    resolve_msa_overlaps: bool = True
    fix_standalone_glycans: bool = False
    of3_weights: bool = False
    # OpenBind-0 (OpenFold3 v0.5.0) featurisation: see of3_features.py. Requires
    # of3_weights; preview-2 (of3_weights alone) is featurised as it always was.
    openbind0: bool = False

  def __init__(self, *, config: Config):
    """Initializes WholePdb data pipeline.

    Args:
      config: Pipeline configuration.
    """
    self._config = config

  def process_structure(
      self,
      struct: structure.Structure,
      random_state: np.random.RandomState,
      ccd: chemical_components.Ccd,
      unpaired_msa_by_chain_id: Mapping[str, str],
      paired_msa_by_chain_id: Mapping[str, str],
      templates_by_chain_id: Mapping[str, Sequence[folding_input.Template]],
      random_seed: int | None = None,
      ccd_leaving: Mapping[tuple[str, int], set[str]] | None = None,
      bond_leaving_atoms: Mapping[tuple[str, int], set[str]] | None = None,
      query_sequence_by_chain_id: Mapping[str, str] | None = None,
      entity_aliases: Mapping[str, str] | None = None,
  ) -> feat_batch.Batch:
    """Computes features for a structure and associated MSAs/templates."""
    if random_seed is None:
      random_seed = random_state.randint(2**31)

    random_state = np.random.RandomState(seed=random_seed)
    logging_name = f'{struct.name}, random_seed={random_seed}'
    logging.info('Processing %s', logging_name)

    # Capture explicit polymer crosslinks before coordinate-based cleaning.
    # FoldInput bonds are user constraints and may intentionally begin open;
    # unrelated malformed bonds should still receive the standard cleanup.
    polymer_polymer_bonds = inter_chain_bonds.get_bond_layout(
        bond_threshold=np.inf,
        struct=struct,
        allowed_chain_types1=list(mmcif_names.POLYMER_CHAIN_TYPES),
        allowed_chain_types2=list(mmcif_names.POLYMER_CHAIN_TYPES),
        include_bond_types=(
            mmcif_names.COVALENT_BOND,
            mmcif_names.DISULFIDE_BRIDGE,
        ),
        allow_multiple_bonds_per_atom=True,
        include_intra_chain_polymer=True,
    )
    if self._config.openbind0:
      polymer_polymer_bonds = of3_features.keep_fully_atomized_bonds(
          polymer_polymer_bonds
      )
    else:
      polymer_polymer_bonds = _without_linear_polymer_backbone_bonds(
          struct,
          polymer_polymer_bonds,
          flatten_non_standard_residues=self._config.flatten_non_standard_residues,
          of3_weights=self._config.of3_weights,
      )

    # Clean structure.
    cleaned_struc = structure_cleaning.clean_structure(
        struct,
        ccd=ccd,
        drop_non_standard_atoms=True,
        drop_missing_sequence=True,
        filter_waters=True,
        filter_hydrogens=True,
        filter_leaving_atoms=self._config.drop_ligand_leaving_atoms,
        only_glycan_ligands_for_leaving_atoms=True,
        covalent_bonds_only=True,
        # The feature layout was captured above; retain valid rows in output.
        remove_polymer_polymer_bonds=False,
        remove_bad_bonds=True,
        fix_standalone_glycans=self._config.fix_standalone_glycans,
    )

    # No chains after cleaning.
    if cleaned_struc.num_chains == 0:
      raise MmcifNumChainsError(f'{logging_name}: No chains in structure!')

    polymer_ligand_bonds, ligand_ligand_bonds = (
        inter_chain_bonds.get_polymer_ligand_and_ligand_ligand_bonds(
            cleaned_struc,
            only_glycan_ligands=False,
            allow_multiple_bonds_per_atom=True,
        )
    )

    # If empty replace with None as this causes errors downstream.
    if ligand_ligand_bonds and not ligand_ligand_bonds.atom_name.size:
      ligand_ligand_bonds = None
    if polymer_ligand_bonds and not polymer_ligand_bonds.atom_name.size:
      polymer_ligand_bonds = None

    # Create the flat output AtomLayout
    empty_output_struc, flat_output_layout = (
        structure_cleaning.create_empty_output_struc_and_layout(
            struc=cleaned_struc,
            ccd=ccd,
            polymer_ligand_bonds=polymer_ligand_bonds,
            ligand_ligand_bonds=ligand_ligand_bonds,
            polymer_bond_source=struct,
            drop_ligand_leaving_atoms=self._config.drop_ligand_leaving_atoms,
            fix_standalone_glycans=self._config.fix_standalone_glycans,
            ccd_leaving=ccd_leaving,
            bond_leaving_atoms=bond_leaving_atoms,
        )
    )

    # Select the tokens for Evoformer.
    # Each token (e.g. a residue) is encoded as one representative atom. This
    # is flexible enough to allow the 1-token-per-atom ligand representation
    # in the future.
    all_tokens, all_token_atoms_layout, standard_token_idxs = (
        features.tokenizer(
            flat_output_layout,
            ccd=ccd,
            max_atoms_per_token=self._config.max_atoms_per_token,
            flatten_non_standard_residues=self._config.flatten_non_standard_residues,
            logging_name=logging_name,
            flatten_mse=self._config.of3_weights,
        )
    )
    total_tokens = len(all_tokens.atom_name)
    if (
        self._config.max_total_residues
        and total_tokens > self._config.max_total_residues
    ):
      raise TotalNumResOutOfRangeError(
          'Total Number of Residues > max_total_residues: '
          f'({total_tokens} > {self._config.max_total_residues})'
      )

    if (
        self._config.min_total_residues
        and total_tokens < self._config.min_total_residues
    ):
      raise TotalNumResOutOfRangeError(
          'Total Number of Residues < min_total_residues: '
          f'({total_tokens} < {self._config.min_total_residues})'
      )

    logging.info(
        'Calculating bucket size for input with %d tokens.', total_tokens
    )
    padded_token_length = calculate_bucket_size(
        total_tokens, self._config.buckets
    )
    logging.info(
        'Got bucket size %d for input with %d tokens, resulting in %d padded'
        ' tokens.',
        padded_token_length,
        total_tokens,
        padded_token_length - total_tokens,
    )

    # Padding shapes for all features.
    num_atoms = padded_token_length * self._config.average_num_atoms_per_token
    # Round up to next multiple of subset size.
    num_atoms = int(
        np.ceil(num_atoms / self._config.atom_cross_att_queries_subset_size)
        * self._config.atom_cross_att_queries_subset_size
    )
    padding_shapes = features.PaddingShapes(
        num_tokens=padded_token_length,
        msa_size=self._config.msa_crop_size,
        num_chains=self._config.pad_num_chains,
        num_templates=self._config.max_templates,
        num_atoms=num_atoms,
    )

    # Create the atom layouts for flat atom cross attention
    batch_atom_cross_att = features.AtomCrossAtt.compute_features(
        all_token_atoms_layout=all_token_atoms_layout,
        queries_subset_size=self._config.atom_cross_att_queries_subset_size,
        keys_subset_size=self._config.atom_cross_att_keys_subset_size,
        padding_shapes=padding_shapes,
    )

    # Extract per-token features
    batch_token_features = features.TokenFeatures.compute_features(
        all_tokens=all_tokens,
        padding_shapes=padding_shapes,
        entity_aliases=entity_aliases,
    )

    # Create reference structure features
    chemical_components_data = struc_chem_comps.populate_missing_ccd_data(
        ccd=ccd,
        chemical_components_data=cleaned_struc.chemical_components_data,  # pyrefly: ignore[bad-argument-type]
        populate_pdbx_smiles=True,
    )

    # Add smiles info to empty_output_struc.
    empty_output_struc = empty_output_struc.copy_and_update_globals(
        chemical_components_data=chemical_components_data
    )
    # Create layouts and store structures for model output conversion.
    batch_convert_model_output = features.ConvertModelOutput.compute_features(
        all_token_atoms_layout=all_token_atoms_layout,
        padding_shapes=padding_shapes,
        flat_output_layout=flat_output_layout,
        empty_output_struc=empty_output_struc,
        polymer_ligand_bonds=polymer_ligand_bonds,  # pyrefly: ignore[bad-argument-type]
        ligand_ligand_bonds=ligand_ligand_bonds,  # pyrefly: ignore[bad-argument-type]
    )

    # Create the PredictedStructureInfo
    batch_predicted_structure_info = (
        features.PredictedStructureInfo.compute_features(
            all_tokens=all_tokens,
            all_token_atoms_layout=all_token_atoms_layout,
            padding_shapes=padding_shapes,
        )
    )

    # Create MSA features
    batch_msa = features.MSA.compute_features(
        all_tokens=all_tokens,
        standard_token_idxs=standard_token_idxs,
        padding_shapes=padding_shapes,
        unpaired_msa_by_chain_id=unpaired_msa_by_chain_id,
        paired_msa_by_chain_id=paired_msa_by_chain_id,
        logging_name=logging_name,
        max_paired_sequence_per_species=self._config.max_paired_sequence_per_species,
        resolve_msa_overlaps=self._config.resolve_msa_overlaps,
        query_sequence_by_chain_id=query_sequence_by_chain_id,
    )

    # Create template features
    batch_templates = features.Templates.compute_features(
        all_tokens=all_tokens,
        standard_token_idxs=standard_token_idxs,
        padding_shapes=padding_shapes,
        templates_by_chain_id=templates_by_chain_id,
        max_templates=self._config.max_templates,
        logging_name=logging_name,
    )

    ref_max_modified_date = self._config.ref_max_modified_date
    conformer_max_iterations = self._config.conformer_max_iterations
    batch_ref_structure, ligand_ligand_bonds = (
        features.RefStructure.compute_features(
            all_token_atoms_layout=all_token_atoms_layout,
            ccd=ccd,
            padding_shapes=padding_shapes,
            chemical_components_data=chemical_components_data,
            random_state=random_state,
            ref_max_modified_date=ref_max_modified_date,  # pyrefly: ignore[bad-argument-type]
            conformer_max_iterations=conformer_max_iterations,
            ligand_ligand_bonds=ligand_ligand_bonds,
        )
    )
    deterministic_ref_structure = None
    if self._config.deterministic_frames:
      deterministic_ref_structure, _ = features.RefStructure.compute_features(
          all_token_atoms_layout=all_token_atoms_layout,
          ccd=ccd,
          padding_shapes=padding_shapes,
          chemical_components_data=chemical_components_data,
          random_state=(
              np.random.RandomState(_DETERMINISTIC_FRAMES_RANDOM_SEED)
          ),
          ref_max_modified_date=ref_max_modified_date,  # pyrefly: ignore[bad-argument-type]
          conformer_max_iterations=None,
          ligand_ligand_bonds=ligand_ligand_bonds,
      )

    # Create ligand-polymer bond features.
    polymer_ligand_bond_info = features.PolymerLigandBondInfo.compute_features(
        all_tokens=all_tokens,
        all_token_atoms_layout=all_token_atoms_layout,
        bond_layout=polymer_ligand_bonds,
        padding_shapes=padding_shapes,
    )
    # Create ligand-ligand bond features.
    ligand_ligand_bond_info = features.LigandLigandBondInfo.compute_features(
        all_tokens,
        ligand_ligand_bonds,
        padding_shapes,
        polymer_polymer_bonds=polymer_polymer_bonds,
    )

    # Create the Pseudo-beta layout for distogram head and distance error head.
    batch_pseudo_beta_info = features.PseudoBetaInfo.compute_features(
        all_token_atoms_layout=all_token_atoms_layout,
        ccd=ccd,
        padding_shapes=padding_shapes,
        logging_name=logging_name,
    )

    # Frame construction.
    batch_frames = features.Frames.compute_features(
        all_tokens=all_tokens,
        all_token_atoms_layout=all_token_atoms_layout,
        ref_structure=(
            deterministic_ref_structure  # pyrefly: ignore[bad-argument-type]
            if self._config.deterministic_frames
            else batch_ref_structure
        ),
        padding_shapes=padding_shapes,
    )

    # Assemble the Batch object.
    batch = feat_batch.Batch(
        msa=batch_msa,
        templates=batch_templates,
        token_features=batch_token_features,
        ref_structure=batch_ref_structure,
        predicted_structure_info=batch_predicted_structure_info,
        polymer_ligand_bond_info=polymer_ligand_bond_info,
        ligand_ligand_bond_info=ligand_ligand_bond_info,
        pseudo_beta_info=batch_pseudo_beta_info,
        atom_cross_att=batch_atom_cross_att,
        convert_model_output=batch_convert_model_output,
        frames=batch_frames,
    )

    return batch

  def process_item(
      self,
      fold_input: folding_input.Input,
      random_state: np.random.RandomState,
      ccd: chemical_components.Ccd,
      random_seed: int | None = None,
  ) -> features.BatchDict:
    """Takes requests from in_queue, adds (key, serialized ex) to out_queue."""
    struct = fold_input.to_structure(ccd=ccd)
    ccd_leaving = None
    if self._config.openbind0:
      ccd_leaving = of3_features.leaving_atoms(struct, fold_input, ccd)
    bond_leaving_atoms = None
    if fold_input.bonded_atom_types is not None and not self._config.openbind0:
      res_names = dict(zip(zip(struct.chain_id, struct.res_id), struct.res_name))
      bond_leaving_atoms = structure_cleaning.declared_bond_leaving_atoms(
          fold_input.covalent_bond_pairs, res_names, ccd
      )
    unpaired_msa_by_chain_id = {}
    paired_msa_by_chain_id = {}
    templates_by_chain_id = {}
    for chain in fold_input.chains:
      if isinstance(
          chain, (folding_input.ProteinChain, folding_input.RnaChain)
      ):
        unpaired_msa_by_chain_id[chain.id] = chain.unpaired_msa
      if isinstance(chain, folding_input.ProteinChain):
        paired_msa_by_chain_id[chain.id] = chain.paired_msa
        templates_by_chain_id[chain.id] = list(chain.templates)  # pyrefly: ignore[bad-argument-type]

    batch = self.process_structure(
        struct=struct,
        random_state=random_state,
        ccd=ccd,
        unpaired_msa_by_chain_id=unpaired_msa_by_chain_id,
        paired_msa_by_chain_id=paired_msa_by_chain_id,
        templates_by_chain_id=templates_by_chain_id,
        random_seed=random_seed,
        ccd_leaving=ccd_leaving,
        bond_leaving_atoms=bond_leaving_atoms,
        # Model-only CCD aliases must not change the MSA query or its profile.
        query_sequence_by_chain_id=(
            {chain.id: chain._sequence for chain in fold_input.protein_chains}
            if self._config.openbind0 else None
        ),
        entity_aliases=features.equivalent_residue_aliases(
            fold_input.residue_type_aliases, ccd
        ) if self._config.openbind0 else None,
    )
    np_example = batch.as_data_dict()

    for name, value in np_example.items():
      if (
          value.dtype.kind not in {'U', 'S'}
          and value.dtype.name != 'object'
          and np.isnan(np.sum(value))
      ):
        raise NanDataError(
            f'Data pipeline output for struct.name={struct.name},'
            f' random_seed={random_seed} contains NaNs. NaN feature: {name}'
        )
    return np_example
