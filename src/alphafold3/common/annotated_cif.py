"""Translate a normalized annotated CIF into AF3 or OpenBind input.

Uses AtomWorks I/O, without importing RFD4, Torch, or a model runner. Both weight
families use this adapter; OpenBind retains its atomized-residue input policy.
"""

from __future__ import annotations

import dataclasses
import gzip
import itertools
import os
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
from atomworks.constants import METAL_ELEMENTS, STANDARD_AA
from atomworks.enums import ChainType
from atomworks.io import CIFWriteConfig, atom_array_to_file, parse
from atomworks.io.config import ParseConfig
from atomworks.io.tools.rdkit import atom_array_to_rdkit
from atomworks.io.utils.atom_array_plus import as_atom_array
from atomworks.io.utils.ccd import (
    atom_array_from_bundled_ccd_code, atom_array_from_ccd_code, custom_ccd_residues, get_available_ccd_codes,
)
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.bonds import hash_atom_array
from biotite.structure import AtomArray, get_all_residue_positions
from biotite.structure.io.pdbx import CIFBlock, CIFCategory, CIFFile
from biotite.structure.io.pdbx.convert import (
    PDBX_BOND_TYPE_TO_ORDER,
    PDBX_BOND_TYPE_TO_TYPE_ID,
)
from biotite.structure.residues import apply_residue_wise, residue_iter

from rdkit import Chem

from alphafold3.common import folding_input
from alphafold3.data.tools import rdkit_utils
from alphafold3.constants import chemical_components, mmcif_names, residue_names

_ATOMIZED_CODE_FORMAT = "L:{index}"
_CHEM_COMP_BOND_EMPTY_LOOP = (
    "loop_\n"
    "_chem_comp_bond.atom_id_1\n"
    "_chem_comp_bond.atom_id_2\n"
    "_chem_comp_bond.value_order\n"
    "_chem_comp_bond.pdbx_aromatic_flag\n"
)


def explicit_bond_categories(array: AtomArray) -> dict[str, dict[str, np.ndarray]]:
    """Serialize actual inter-residue bonds without inferring or omitting canonical links."""
    if array.bonds is None:
        return {}
    left, right, order = array.bonds.as_array().T
    positions = get_all_residue_positions(array)
    inter = positions[left] != positions[right]
    left, right, order = left[inter], right[inter], order[inter]
    if not len(left):
        return {}
    columns = {
        "id": np.arange(1, len(left) + 1),
        "conn_type_id": np.array([PDBX_BOND_TYPE_TO_TYPE_ID[o] for o in order]),
        "pdbx_value_order": np.array(
            [PDBX_BOND_TYPE_TO_ORDER[o] or "?" for o in order]
        ),
    }
    for partner, indices in enumerate((left, right), 1):
        for field, annotation in (
            ("label_asym_id", "chain_id"),
            ("label_comp_id", "res_name"),
            ("label_seq_id", "res_id"),
            ("label_atom_id", "atom_name"),
        ):
            columns[f"ptnr{partner}_{field}"] = array.get_annotation(annotation)[
                indices
            ]
        columns[f"pdbx_ptnr{partner}_PDB_ins_code"] = np.where(
            array.ins_code[indices] == "", ".", array.ins_code[indices]
        )
        if "transformation_id" in array.get_annotation_categories():
            columns[f"ptnr{partner}_transformation_id"] = array.transformation_id[
                indices
            ].astype(str)
    return {"struct_conn": columns}


def _inject_empty_chem_comp_bond(cif_str: str) -> str:
    """Inject an empty _chem_comp_bond loop into any CIF block that lacks one."""

    def _process_block(block: str) -> str:
        if "_chem_comp_bond.atom_id_1" in block:
            return block
        stripped = block.rstrip()
        if stripped.endswith("#"):
            return stripped[:-1] + _CHEM_COMP_BOND_EMPTY_LOOP + "#\n"
        return stripped + "\n" + _CHEM_COMP_BOND_EMPTY_LOOP

    parts = re.split(r"(?=^data_)", cif_str, flags=re.MULTILINE)
    return "".join(_process_block(p) if p.startswith("data_") else p for p in parts)


def _rename_residues_for_af3(atom_array: AtomArray) -> AtomArray:
    """Preserve waters, UNL and protein-linked modifiers via observed-atom custom CCDs."""
    renamed = atom_array.copy()
    ensure_annotations(renamed, "is_polymer", "is_standard_aa")
    residue_starts = struc.get_residue_starts(renamed, add_exclusive_stop=True)
    atom_to_residue = np.repeat(
        np.arange(len(residue_starts) - 1), np.diff(residue_starts)
    )

    # AF3 drops water chains in both from_mmcif and cleaning, and all-UNL chains in cleaning.
    # Custom non-CCD residue names bypass those filters.
    water_mask = struc.filter_solvent(renamed)
    filtered_mask = water_mask | (renamed.res_name == "UNL")
    modifier_residues = set(atom_to_residue[filtered_mask].tolist())
    if "chain_type" in renamed.get_annotation_categories():
        renamed.chain_type[water_mask] = ChainType.NON_POLYMER
    bonds = renamed.bonds.as_array()[:, :2] if renamed.bonds is not None else []
    for atom_i, atom_j in bonds:
        atom_i, atom_j = int(atom_i), int(atom_j)
        if atom_to_residue[atom_i] == atom_to_residue[atom_j]:
            continue
        for polymer_atom, modifier_atom in ((atom_i, atom_j), (atom_j, atom_i)):
            if (
                renamed.is_polymer[polymer_atom]
                and renamed.is_standard_aa[polymer_atom]
                and not renamed.is_polymer[modifier_atom]
            ):
                modifier_residues.add(int(atom_to_residue[modifier_atom]))
                break

    if not modifier_residues:
        return atom_array
    if renamed.bonds is None:
        renamed.bonds = struc.BondList(len(renamed))

    res_names = np.asarray(renamed.res_name).astype(object)
    existing_codes = set(np.unique(renamed.res_name).astype(str).tolist())
    code_by_graph: dict[str, str] = {}
    graph_annotations = ("element", "atom_name", "res_name")
    if "charge" in renamed.get_annotation_categories():
        graph_annotations += ("charge",)
    next_index = 0
    for residue_index in sorted(modifier_residues):
        start, stop = (
            int(residue_starts[residue_index]),
            int(residue_starts[residue_index + 1]),
        )
        graph_hash = hash_atom_array(
            renamed[start:stop],
            annotations=graph_annotations,
            bond_order=True,
            cast_aromatic_bonds_to_same_type=True,
            use_md5=True,
        )
        if graph_hash not in code_by_graph:
            code = _ATOMIZED_CODE_FORMAT.format(index=next_index)
            next_index += 1
            while code in existing_codes:
                code = _ATOMIZED_CODE_FORMAT.format(index=next_index)
                next_index += 1
            code_by_graph[graph_hash] = code
            existing_codes.add(code)
        res_names[start:stop] = code_by_graph[graph_hash]

    renamed.set_annotation("res_name", res_names.astype(str))
    for name in ("is_standard_aa", "is_standard_dna", "is_standard_rna"):
        if name in renamed.get_annotation_categories():
            renamed.del_annotation(name)
    return renamed


def _amide_leaving_atom(atoms: AtomArray, carbon: int, nitrogen: int) -> str | None:
    """Identify a parent amide nitrogen replaced in the supplied covalent product."""
    if atoms.res_name[carbon] not in STANDARD_AA or (atoms.element[carbon], atoms.element[nitrogen]) != ("C", "N"):
        return None
    neighbors, orders = atoms.bonds.get_bonds(carbon)
    if orders.sum() != 4 or not ((atoms.element[neighbors] == "O") & (orders == 2)).any():
        return None
    template = atom_array_from_bundled_ccd_code(str(atoms.res_name[carbon]))
    template = template[~np.isin(template.element, ("H", "D", "T"))]
    center = np.flatnonzero(template.atom_name == atoms.atom_name[carbon])
    if len(center) != 1:
        return None
    neighbors, orders = template.bonds.get_bonds(int(center[0]))
    same_residue = (atoms.chain_id == atoms.chain_id[carbon]) & (atoms.res_id == atoms.res_id[carbon])
    present = set(atoms.atom_name[same_residue])
    missing = [str(template.atom_name[i]) for i, order in zip(neighbors, orders, strict=True)
               if order == 1 and template.element[i] == "N" and len(template.bonds.get_bonds(int(i))[0]) == 1
               and template.atom_name[i] not in present]
    if len(missing) > 1:
        raise ValueError("Ambiguous replaced amide nitrogen")
    return missing[0] if missing else None


def _atomize_linked_residues(atom_array: AtomArray, *, ligand_bonds: bool) -> AtomArray:
    """Assign custom CCD codes to linked products requiring atom-level representation.

    Both families need reacted amides; OpenBind also needs explicit nonbackbone links.
    """
    if atom_array.bonds is None:
        return atom_array
    ensure_annotations(atom_array, "is_protein", "is_nucleic_acid")
    is_polymer = atom_array.is_protein | atom_array.is_nucleic_acid

    targets: set[tuple[str, int]] = set()
    positions = get_all_residue_positions(atom_array)
    for i, j, bond_type in atom_array.bonds.as_array():
        if positions[i] == positions[j]:
            continue
        if bond_type == 1 and (
            _amide_leaving_atom(atom_array, int(i), int(j)) or _amide_leaving_atom(atom_array, int(j), int(i))
        ):
            targets.update((str(atom_array.chain_id[k]), int(atom_array.res_id[k]))
                           for k in (i, j) if atom_array.res_name[k] in STANDARD_AA)
        if ligand_bonds and bond_type == 1:
            left, right = sorted((i, j), key=positions.__getitem__)
            peptide = (
                atom_array.chain_id[left] == atom_array.chain_id[right]
                and positions[right] == positions[left] + 1
                and (atom_array.atom_name[left], atom_array.atom_name[right]) == ("C", "N")
            )
            if not peptide:
                targets.update((str(atom_array.chain_id[k]), int(atom_array.res_id[k]))
                               for k in (i, j) if atom_array.res_name[k] in STANDARD_AA)
        if not ligand_bonds or is_polymer[i] == is_polymer[j]:
            continue
        polymer_idx = i if is_polymer[i] else j
        # Non-standard residues are already atomized by AF3, so leave their identity alone.
        if str(atom_array.res_name[polymer_idx]) not in STANDARD_AA:
            continue
        targets.add(
            (str(atom_array.chain_id[polymer_idx]), int(atom_array.res_id[polymer_idx]))
        )

    if not targets:
        return atom_array
    renamed = atom_array.copy()
    # Skip codes already present, including any minted by _rename_residues_for_af3,
    # so two structurally different residues never share one custom CCD code.
    existing_codes = set(np.unique(renamed.res_name).astype(str).tolist())
    next_index = 1
    for chain_id, res_id in sorted(targets):
        code = _ATOMIZED_CODE_FORMAT.format(index=next_index)
        next_index += 1
        while code in existing_codes:
            code = _ATOMIZED_CODE_FORMAT.format(index=next_index)
            next_index += 1
        existing_codes.add(code)
        mask = (renamed.chain_id == chain_id) & (renamed.res_id == res_id)
        renamed.res_name[mask] = code
    for name in ("is_standard_aa", "is_standard_dna", "is_standard_rna"):
        if name in renamed.get_annotation_categories():
            renamed.del_annotation(name)
    return renamed


def _build_af3_template_dict(
    atom_array: AtomArray, template_mask: np.ndarray
) -> dict[str, dict] | None:
    """Build AF3 templates using the selection resolved before residue and chain renaming.

    Args:
        atom_array: Original structure before model aliases; selected targets must be finite.
        template_mask: Boolean selection aligned to ``atom_array`` after filtering.

    Returns:
        Dict mapping chain ID → template dict, or ``None`` if the selection contains no atoms.
    """
    if not np.any(template_mask):
        return None

    ensure_annotations(atom_array, "is_protein")
    non_protein_templated = template_mask & ~atom_array.is_protein
    if np.any(non_protein_templated):
        bad_res = np.unique(atom_array.res_name[non_protein_templated])
        raise ValueError(
            f"Template query  selects non-protein residues: {bad_res}. "
            "AF3 structural templating is only supported for protein chains; "
            "exclude them in the query (e.g. '& ~is_nucleic_acid')."
        )

    template_dict: dict[str, dict] = {}
    for chain_id in np.unique(atom_array.chain_id):
        chain_mask = atom_array.chain_id == chain_id
        chain_atoms = atom_array[chain_mask]
        chain_template_mask = template_mask[chain_mask]
        if not np.any(chain_template_mask):
            continue

        residue_is_templated_any = apply_residue_wise(
            chain_atoms, chain_template_mask, np.any
        )

        query_indices = np.where(residue_is_templated_any)[0].tolist()
        template_atoms = chain_atoms.copy()
        template_atoms.coord[chain_template_mask] = template_atoms.get_annotation(
            "condition_coordinate_1_atom"
        )[chain_template_mask]
        # Keep the complete sequence for OpenBind's whole-chain realignment;
        # a repeated sparse fragment can otherwise align to a different residue.
        # Only selected atoms are written below, so unselected coordinates never
        # become template evidence. Templates do not consume covalent bonds.
        template_atoms.bonds = None
        template_atoms.set_annotation("occupancy", np.ones(len(template_atoms)))
        template_atoms.set_annotation("b_factor", np.zeros(len(template_atoms)))
        if "entity_id" in template_atoms.get_annotation_categories():
            template_atoms.del_annotation("entity_id")
        config = CIFWriteConfig(
            id=f"template_chain_{chain_id}",
            include_entity_categories=True,
            save_standard_annotations=False,
            extra_categories={
                "pdbx_audit_revision_history": {
                    "revision_date": date.today().isoformat()
                }
            },
        )
        cif = CIFFile.deserialize(atom_array_to_file(template_atoms, config=config))
        sites = cif.block["atom_site"]
        selected_rows = chain_template_mask[sites["atom_array_index"].as_array(int)]
        cif.block["atom_site"] = CIFCategory(
            {key: column.as_array()[selected_rows] for key, column in sites.items()}
        )
        template_dict[chain_id] = {
            "mmcif": cif.serialize(),
            "query_indices": query_indices,
            "template_indices": query_indices,
        }
    return template_dict or None


def _validate_reference_stereochemistry(residue: AtomArray, template: AtomArray) -> None:
    """Reject a reference that contradicts any fully observed tetrahedral center."""
    observed = {str(name): i for i, name in enumerate(residue.atom_name)}
    for center in np.flatnonzero(np.isin(template.stereo, ("R", "S"))):
        if str(template.atom_name[center]) not in observed:
            continue
        neighbors, _ = template.bonds.get_bonds(int(center))
        retained = [int(i) for i in neighbors if template.element[i] not in ("H", "D")
                    and str(template.atom_name[i]) in observed]
        for group in itertools.combinations(retained, 3):
            indices = [int(center), *group]
            reference = template.coord[indices]
            actual = residue.coord[[observed[str(template.atom_name[i])] for i in indices]]
            if not np.isfinite(actual).all() or not np.isfinite(reference).all():
                continue
            expected_volume = float(np.linalg.det(reference[1:] - reference[0]))
            actual_volume = float(np.linalg.det(actual[1:] - actual[0]))
            if abs(expected_volume) < .05 or abs(actual_volume) < .05 or expected_volume * actual_volume < 0:
                raise ValueError("Observed local stereochemistry conflicts with the reference geometry")


def _complete_reference_geometry(residue: AtomArray, template: AtomArray) -> AtomArray:
    """Fill missing local tetrahedral geometry from a compatible authored CCD."""
    observed = {str(name): i for i, name in enumerate(residue.atom_name)}
    names = {str(name): i for i, name in enumerate(template.atom_name)}
    finite = np.isfinite(residue.coord).all(axis=1)
    if finite.all() or not np.isfinite(template.coord).all():
        return residue
    needed = False
    for center in np.flatnonzero(np.isin(template.stereo, ("R", "S"))):
        if str(template.atom_name[center]) not in observed:
            continue
        neighbors, _ = template.bonds.get_bonds(int(center))
        retained = [int(i) for i in neighbors if template.element[i] not in ("H", "D")
                    and str(template.atom_name[i]) in observed]
        local = [int(center), *retained]
        needed |= not finite[[observed[str(template.atom_name[i])] for i in local]].all()
    if not needed:
        return residue
    # Missing alkene geometry remains unsupported; a tetrahedral fit cannot specify E/Z.
    for left, right, order in template.bonds.as_array():
        if order != 2:
            continue
        if all(any(i != other and template.element[i] not in ("H", "D")
                   for i in template.bonds.get_bonds(int(center))[0])
               for center, other in ((left, right), (right, left))):
            return residue
    reference = template.coord[[names[str(name)] for name in residue.atom_name]]
    if finite.any():
        if finite.sum() < 3 or np.linalg.matrix_rank(residue.coord[finite] - residue.coord[finite].mean(0)) < 2:
            return residue
        reference = struc.superimpose(residue.coord[finite], reference[finite]).apply(reference)
    completed = residue.copy()
    completed.coord[~finite] = reference[~finite]
    _validate_reference_stereochemistry(completed, template)
    return completed


def _alias_reference_ccd(
    residue: AtomArray,
    template: AtomArray,
    external_bonds: Mapping[tuple[str, int, str], int],
    *,
    authored_reference: bool = False,
) -> CIFBlock:
    """Retain CCD stereochemical context and cap cut reference-fragment bonds."""
    names = {str(name): i for i, name in enumerate(template.atom_name)}
    if str(template.res_name[0]) in STANDARD_AA and not np.isfinite(residue.coord).all():
        # Standard amino-acid identity specifies its reference stereochemistry.
        _validate_reference_stereochemistry(residue, template)
        residue = residue.copy()
        residue.coord = template.coord[[names[str(name)] for name in residue.atom_name]].copy()
    elif authored_reference:
        residue = _complete_reference_geometry(residue, template)
    context: dict[int, int] = {}
    for name in residue.atom_name:
        index = names[str(name)]
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), str(name))
        if not external_bonds.get(key) or template.stereo[index] not in ("R", "S"):
            continue
        neighbors, _ = template.bonds.get_bonds(index)
        todo = list(neighbors)
        while todo:
            neighbor = int(todo.pop())
            if (neighbor in context or template.atom_name[neighbor] in residue.atom_name
                    or template.element[neighbor] in ("H", "D")
                    or not template.is_leaving_atom[neighbor]):
                continue
            context[neighbor] = index
            todo.extend(template.bonds.get_bonds(neighbor)[0])
    if context:
        # Replacing a sugar's leaving O1 with H erases anomeric C1 stereo.
        # Native declared-bond handling removes these atoms from prediction layouts.
        extra = template[sorted(context)].copy()
        observed = {str(name): i for i, name in enumerate(residue.atom_name)}
        for center in set(context.values()):
            neighbors, _ = template.bonds.get_bonds(center)
            anchors = [center, *[int(i) for i in neighbors if str(template.atom_name[i]) in observed]]
            fixed = residue.coord[[observed[str(template.atom_name[i])] for i in anchors]]
            if len(anchors) < 3 or not np.isfinite(fixed).all():
                raise ValueError("Missing local geometry for a stereogenic reference attachment")
            transform = struc.superimpose(fixed, template.coord[anchors])
            selected = np.array([context[i] == center for i in sorted(context)])
            extra.coord[selected] = transform.apply(extra.coord[selected])
        extra.chain_id[:] = residue.chain_id[0]
        extra.res_id[:] = residue.res_id[0]
        extra.res_name[:] = residue.res_name[0]
        residue = struc.concatenate([as_atom_array(residue, suppress_loss_warnings=True), extra])
        indices = {str(name): i for i, name in enumerate(residue.atom_name)}
        for left, right, order in template.bonds.as_array():
            left_name, right_name = str(template.atom_name[left]), str(template.atom_name[right])
            if ((int(left) in context or int(right) in context)
                    and left_name in indices and right_name in indices):
                residue.bonds.add_bond(indices[left_name], indices[right_name], int(order))
    mol = Chem.RWMol(atom_array_to_rdkit(
        residue, hydrogen_policy="keep", sanitize=False,
        attempt_fixing_corrupted_molecules=False, set_coord=True,
    ))
    # AtomWorks coordination edges are undirected; RDKit counts donor -> metal.
    for left, right, order in residue.bonds.as_array():
        if (
            order == struc.BondType.COORDINATION
            and residue.element[left].upper() in METAL_ELEMENTS
            and residue.element[right].upper() not in METAL_ELEMENTS
        ):
            mol.RemoveBond(int(left), int(right))
            mol.AddBond(int(right), int(left), Chem.BondType.DATIVE)
    for atom in mol.GetAtoms():
        name = atom.GetProp("atom_name")
        matches = np.flatnonzero(template.atom_name == name)
        if len(matches) != 1:
            raise ValueError(f"Ambiguous reference atom {template.res_name[0]}:{name}")
        neighbors, orders = template.bonds.get_bonds(int(matches[0]))
        caps = ~np.isin(template.atom_name[neighbors], residue.atom_name)
        if np.any(~np.isin(orders[caps], (1, 2, 3))):
            raise ValueError(f"Cannot cap cut aromatic reference bonds at {name}")
        hydrogens = int(orders[caps].sum())
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), name)
        if (atom.GetSymbol() == "N" and atom.GetFormalCharge() == 0 and external_bonds.get(key)
                and all(bond.GetBondType() == Chem.BondType.SINGLE for bond in atom.GetBonds())):
            # A reacted neutral amine cannot inherit the protonated parent's valence.
            hydrogens = min(hydrogens, max(0, 3 - atom.GetDegree()))
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(hydrogens)
    Chem.SanitizeMol(mol)
    capped = False
    for atom in mol.GetAtoms():
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), atom.GetProp("atom_name"))
        count = min(atom.GetNumRadicalElectrons(), external_bonds.get(key, 0))
        if count:
            # Authored reaction products may already omit displaced CCD atoms/Hs.
            # Restore only the valence exposed by cutting a declared covalent bond.
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + count)
            atom.SetNumRadicalElectrons(atom.GetNumRadicalElectrons() - count)
            capped = True
    if capped:
        Chem.SanitizeMol(mol)
    coords = mol.GetConformer().GetPositions()
    for stereo in Chem.FindPotentialStereo(mol):
        if stereo.type == Chem.StereoType.Atom_Tetrahedral:
            centers = [stereo.centeredOn]
        elif stereo.type == Chem.StereoType.Bond_Double:
            bond = mol.GetBondWithIdx(stereo.centeredOn)
            centers = [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()]
        else:
            continue
        local = set(centers)
        for index in centers:
            local.update(a.GetIdx() for a in mol.GetAtomWithIdx(index).GetNeighbors() if a.GetAtomicNum() > 1)
        if not np.isfinite(coords[sorted(local)]).all():
            names = ":".join(mol.GetAtomWithIdx(i).GetProp("atom_name") for i in centers)
            raise ValueError(
                "Unresolved local coordinates cannot specify reference stereochemistry "
                f"for {template.res_name[0]}:{names}"
            )
    Chem.AssignStereochemistryFrom3D(mol)
    # H coordinates retain tetrahedral orientation when the CCD is read again.
    mol = Chem.AddHs(mol, addCoords=True)
    ccd = rdkit_utils.mol_to_ccd_cif(mol, str(residue.res_name[0]))
    reference = CIFFile.deserialize(ccd.to_string()).block
    if context:
        flags = dict(zip(template.atom_name, template.is_leaving_atom, strict=True))
        reference["chem_comp_atom"]["pdbx_leaving_atom_flag"] = [
            "Y" if flags.get(name, False) else "N"
            for name in reference["chem_comp_atom"]["atom_id"].as_array(str)
        ]
    return reference


def _build_user_ccd_string(
    atom_array: AtomArray, alias_parents: Mapping[str, str] | None = None
) -> str | None:
    """Build the user CCD string for AF3 from the input AtomArray.

    Anything that is not a standard polymer residue is added to the user CCD.
    This ensures that reusing residue names from the CCD is handled correctly.

    NOTE: This will not handle the situation where a given residue name means
    two different things within the same AtomArray. That should never be done.

    Args:
        atom_array: Input structure as an AtomArray.
        alias_parents: Original component codes for adapter-generated aliases.

    Returns:
        Multi-block CIF string for non-standard residues, or ``None``.
    """
    ensure_annotations(
        atom_array, "is_standard_aa", "is_standard_dna", "is_standard_rna"
    )
    nonstandard_mask = ~(
        atom_array.is_standard_aa
        | atom_array.is_standard_dna
        | atom_array.is_standard_rna
    )
    if not np.any(nonstandard_mask):
        return None

    user_ccd_arrays: dict[str, AtomArray] = {}
    for res_array in residue_iter(atom_array[nonstandard_mask]):
        res_name = res_array.res_name[0]
        user_ccd_arrays.setdefault(res_name, res_array)

    registry = getattr(atom_array, "_custom_ccd_registry", {})
    references = dict(alias_parents or {})
    for name in user_ccd_arrays.keys() & registry.keys():
        if not np.isfinite(registry[name].coord).all():
            # Unaliased reaction products also need local stereo when their
            # supplied CCD has no usable reference geometry.
            references.setdefault(name, name)
    external_bonds: dict[tuple[str, int, str], int] = {}
    if references and atom_array.bonds is not None:
        positions = get_all_residue_positions(atom_array)
        for left, right, order in atom_array.bonds.as_array():
            if positions[left] == positions[right] or order not in (1, 2, 3):
                continue
            for index in (left, right):
                key = (str(atom_array.chain_id[index]), int(atom_array.res_id[index]), str(atom_array.atom_name[index]))
                external_bonds[key] = external_bonds.get(key, 0) + int(order)

    config = CIFWriteConfig(
        include_entity_categories=True,
        id="user_ccd_entry",
        extra_categories={
            "pdbx_audit_revision_history": {"revision_date": date.today().isoformat()}
        },
    )
    user_ccd_cif_blocks = {
        name: CIFFile.deserialize(atom_array_to_file(arr, config=config)).block
        for name, arr in user_ccd_arrays.items()
    }
    with custom_ccd_residues(registry):
        available = get_available_ccd_codes()
        for alias, parent in references.items():
            if alias not in user_ccd_arrays or parent not in available:
                continue
            template = atom_array_from_ccd_code(parent)
            # A heavy-only authored component does not authorize inferred Hs.
            if not np.isin(template.element, ("H", "D")).any():
                continue
            reference = _alias_reference_ccd(
                user_ccd_arrays[alias], template, external_bonds, authored_reference=parent in registry,
            )
            original_atoms = user_ccd_cif_blocks[alias]["chem_comp_atom"]
            reference_atoms = reference["chem_comp_atom"]
            names = reference_atoms["atom_id"].as_array(str)
            for field, column in original_atoms.items():
                if field not in reference_atoms:
                    values = dict(zip(
                        original_atoms["atom_id"].as_array(str),
                        column.as_array(str), strict=True,
                    ))
                    reference_atoms[field] = [values.get(name, "?") for name in names]
            for category in ("chem_comp_atom", "chem_comp_bond"):
                if category in reference:
                    user_ccd_cif_blocks[alias][category] = reference[category]

    for block in user_ccd_cif_blocks.values():
        if "chem_comp_bond" not in block:
            continue
        bonds = block["chem_comp_bond"]
        names = np.sort(np.column_stack([bonds[f"atom_id_{i}"].as_array(str) for i in (1, 2)]), axis=1)
        order = np.lexsort((names[:, 1], names[:, 0]))
        block["chem_comp_bond"] = CIFCategory({key: column.as_array()[order] for key, column in bonds.items()})

    return _inject_empty_chem_comp_bond(CIFFile(user_ccd_cif_blocks).serialize())


def _resolve_path_or_string(value: str) -> str:
    if "\n" not in value and os.path.exists(value):
        return Path(value).read_text()
    return value


def _validate_openbind_polymer_atoms(atoms: AtomArray, user_ccd: str | None) -> None:
    """Reject requested atoms removed by OpenBind's native polymer policy."""
    ensure_annotations(atoms, "is_protein", "is_nucleic_acid")
    standard = {*residue_names.PROTEIN_TYPES_WITH_UNKNOWN, *residue_names.NUCLEIC_TYPES_WITH_2_UNKS}
    ccd = chemical_components.Ccd(user_ccd=user_ccd)
    for residue in residue_iter(atoms[atoms.is_protein | atoms.is_nucleic_acid]):
        code = str(residue.res_name[0])
        leaving = {"OXT"} if residue.is_protein[0] else {"OP3", "O3P"}
        if code not in standard:
            entry = ccd.get(code) or {}
            leaving = {name for name, flag, element in zip(
                entry.get("_chem_comp_atom.atom_id", ()),
                entry.get("_chem_comp_atom.pdbx_leaving_atom_flag", ()),
                entry.get("_chem_comp_atom.type_symbol", ()), strict=True,
            ) if flag == "Y" and element != "H"} or leaving
        # The output contract already permits the native terminal peptide OXT omission.
        missing = leaving & set(residue.atom_name)
        if residue.is_protein[0] and "OXT" in missing:
            terminal = atoms[np.flatnonzero(atoms.chain_id == residue.chain_id[0])[-1]]
            if (residue.res_id[0] == terminal.res_id
                    and residue.ins_code[0] == terminal.ins_code):
                missing.discard("OXT")
        if missing:
            raise ValueError(
                f"OpenBind cannot retain requested polymer atoms {sorted(missing)} "
                f"in {code} at chain {residue.chain_id[0]} residue {residue.res_id[0]}"
            )


def build_fold_input_from_cif(
    *,
    cif_string: str,
    cif_name: str,
    paired_msa: dict[str, str] | None,
    unpaired_msa: dict[str, str] | None,
    template: dict[str, Any] | None,
    user_ccd: str | None,
    rng_seeds: Sequence[int] | None = None,
) -> folding_input.Input:
    """Create an AF3 input from a CIF and optional per-chain overrides.

    ``from_mmcif`` samples a seed at random, so refolds are reproducible only when
    ``rng_seeds`` is passed.
    """
    user_ccd_string = (
        _resolve_path_or_string(user_ccd) if user_ccd is not None else None
    )
    ccd = chemical_components.Ccd(user_ccd=user_ccd_string)
    fold_input = folding_input.Input.from_mmcif(
        cif_string, ccd=ccd, strict_polymer_types=True, fix_mse_residues=False
    )
    replacements: dict[str, Any] = {"name": cif_name, "user_ccd": user_ccd_string}
    if rng_seeds is not None:
        replacements["rng_seeds"] = tuple(int(seed) for seed in rng_seeds)
    fold_input = dataclasses.replace(fold_input, **replacements)

    paired_msa_by_chain = {
        chain_id: _resolve_path_or_string(value)
        for chain_id, value in (paired_msa or {}).items()
    }
    unpaired_msa_by_chain = {
        chain_id: _resolve_path_or_string(value)
        for chain_id, value in (unpaired_msa or {}).items()
    }
    template_by_chain: dict[str, dict[str, Any]] = {}
    for chain_id, value in (template or {}).items():
        if isinstance(value, str):
            template_by_chain[chain_id] = {
                "mmcif": _resolve_path_or_string(value),
                "query_indices": None,
                "template_indices": None,
            }
        else:
            template_by_chain[chain_id] = {
                "mmcif": _resolve_path_or_string(value["mmcif"]),
                "query_indices": value.get("query_indices"),
                "template_indices": value.get("template_indices"),
            }

    for chain in fold_input.chains:
        if not isinstance(chain, folding_input.ProteinChain):
            continue
        templates: Sequence[folding_input.Template] = ()
        if chain.id in template_by_chain:
            template_value = template_by_chain[chain.id]
            query_indices = template_value["query_indices"]
            template_indices = template_value["template_indices"]
            if query_indices is None:
                query_to_template = {
                    index: index for index in range(len(chain.sequence))
                }
            else:
                if template_indices is None:
                    raise ValueError(
                        f"Template for chain {chain.id!r} has query_indices but no template_indices"
                    )
                query_to_template = dict(
                    zip(query_indices, template_indices, strict=True)
                )
            templates = (
                folding_input.Template(
                    mmcif=template_value["mmcif"],
                    query_to_template_map=query_to_template,
                ),
            )
        chain._templates = templates
        chain._paired_msa = paired_msa_by_chain.get(chain.id, "")
        chain._unpaired_msa = unpaired_msa_by_chain.get(chain.id, "")

    # The loop above fills MSAs in for protein chains only, so an RNA chain would reach
    # featurisation with unpaired_msa=None, which AF3 rejects; "" is its "custom MSA, no sequences".
    for chain in fold_input.rna_chains:
        if chain.unpaired_msa is None:
            chain._unpaired_msa = unpaired_msa_by_chain.get(chain.id, "")
    return fold_input


def annotated_cif_to_input(
    path: str | Path,
    *,
    name: str | None = None,
    rng_seeds: Sequence[int] | None = None,
    openbind0: bool = False,
    prepared_path: str | Path | None = None,
) -> folding_input.Input:
    """Read one materialized assembly and its per-chain MSA paths.

    Coordinate annotations are soft protein templates, not hard constraints.
    ``prepared_path`` optionally records the model's residue aliases for mapping
    its predictions back to the original atoms. It does not change coordinates.
    """
    path = Path(path)
    parsed = parse(
        path,
        config=ParseConfig.from_preset(
            "minimal",
            keep_cif_block=True,
            return_atom_array_plus=True,
            cif_ccd_on_mismatch="ignore",
            add_bond_types_from_struct_conn=("covale", "disulf", "metalc"),
        ),
    )
    atoms = parsed["asym_unit"][0]
    block = parsed["cif_block"]
    if "template_hits_by_chain_id" in block:
        raise ValueError(
            "AF3/OpenBind does not accept template search hits through this adapter"
        )
    groups = block.get("condition_CoordinateGroup_1_atom")
    if groups is not None and (groups["val"].as_array(int) > 0).any():
        raise ValueError(
            "Normalize internal coordinate groups before building templates"
        )
    targets = np.full((len(atoms), 3), np.nan)
    category = block.get("condition_coordinate_1_atom")
    if category is not None:
        indices = category["idx0"].as_array(int)
        values = np.column_stack(
            [category[f"val{i}"].as_array(float) for i in range(3)]
        )
        if (
            block["atom_site"].row_count != len(atoms)
            or (indices < 0).any()
            or (indices >= len(atoms)).any()
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("Ambiguous atom indices in coordinate annotation")
        if not np.all(np.isfinite(values).all(axis=1) | np.isnan(values).all(axis=1)):
            raise ValueError("Partially defined coordinate annotation")
        targets[indices] = values
    atoms.set_annotation("condition_coordinate_1_atom", targets)
    msas = {}
    if "msa_paths_by_chain_id" in block:
        for chain, column in block["msa_paths_by_chain_id"].items():
            if chain not in atoms.chain_id:
                raise ValueError(f"MSA refers to absent chain {chain}")
            ref = path.parent / column.as_item()
            with (gzip.open if ref.suffix == ".gz" else open)(ref, "rt") as handle:
                msas[chain] = handle.read()
    # Template chemistry belongs to the supplied structure. Model-only aliases
    # (e.g. a glycan-linked ASN) must not turn a standard template residue into UNK.
    resolved = np.isfinite(atoms.coord).all(axis=1)
    selected = np.isfinite(targets).all(axis=1)
    if not resolved.any():
        raise ValueError("The fully unresolved input has no atom sites for the CIF parser")
    # Query indices include unresolved residues; only selected atoms enter templates.
    templates = _build_af3_template_dict(atoms, selected)
    original_names = atoms.res_name
    atoms = _rename_residues_for_af3(atoms)
    atoms = _atomize_linked_residues(atoms, ligand_bonds=openbind0)
    parents = {
        code: original
        for code, original in zip(atoms.res_name, original_names, strict=True)
        if code != original
    }
    user_ccd = _build_user_ccd_string(atoms, parents)
    if openbind0:
        _validate_openbind_polymer_atoms(atoms, user_ccd)
    if prepared_path is not None:
        prepared_path = Path(prepared_path)
        prepared_path.parent.mkdir(parents=True, exist_ok=True)
        atom_array_to_file(
            atoms,
            prepared_path,
            config=CIFWriteConfig(
                id="prepared_input",
                include_entity_categories=True,
                extra_categories=explicit_bond_categories(atoms),
            ),
        )
    atoms.set_annotation("occupancy", np.ones(len(atoms)))
    atoms.set_annotation("b_factor", np.zeros(len(atoms)))
    if "entity_id" in atoms.get_annotation_categories():
        atoms.del_annotation("entity_id")
    cif = CIFFile.deserialize(atom_array_to_file(
        atoms.copy(),
        config=CIFWriteConfig(
            id=name or path.stem, include_entity_categories=True,
            extra_categories=explicit_bond_categories(atoms),
        ),
    ))
    # Retain full polymer sequence metadata while omitting unobserved atom sites.
    sites = cif.block["atom_site"]
    chain_entities = dict(zip(
        sites["label_asym_id"].as_array(str), sites["label_entity_id"].as_array(str), strict=True,
    ))
    cif.block["struct_asym"] = CIFCategory({
        "id": list(chain_entities), "entity_id": list(chain_entities.values()),
    })
    polymer_entities = cif.block["entity_poly"]["entity_id"].as_array(str) if "entity_poly" in cif.block else []
    nonpoly = ~np.isin(sites["label_entity_id"].as_array(str), polymer_entities)
    if nonpoly.any():
        # Match native parsing's temporary scheme for single/multi-residue ligands,
        # using the full input to retain unobserved residues and author insertions.
        fields = ("label_asym_id", "label_comp_id", "auth_seq_id", "pdbx_PDB_ins_code", "auth_asym_id")
        records = list(dict.fromkeys(zip(*(sites[k].as_array(str)[nonpoly] for k in fields), strict=True)))
        cif.block["pdbx_nonpoly_scheme"] = CIFCategory(dict(zip(
            ("asym_id", "mon_id", "pdb_seq_num", "pdb_ins_code", "pdb_strand_id"),
            zip(*records, strict=True), strict=True,
        )))
    keep = resolved[sites["atom_array_index"].as_array(int)]
    cif.block["atom_site"] = CIFCategory({key: column.as_array()[keep] for key, column in sites.items()})
    requested_bonds = None
    coordination_bonds = ()
    if "struct_conn" in cif.block:
        # Retain chemical connection types and unresolved endpoints separately
        # from the native structure parser's observed-only bond representation.
        links = cif.block["struct_conn"]
        endpoints = [list(zip(
            map(str, links[f"ptnr{i}_label_asym_id"].as_array(str)),
            map(int, links[f"ptnr{i}_label_seq_id"].as_array(int)),
            map(str, links[f"ptnr{i}_label_atom_id"].as_array(str)), strict=True,
        )) for i in (1, 2)]
        declared_bonds = tuple(zip(*endpoints, strict=True))
        coordination_bonds = tuple(pair for pair, kind in zip(
            declared_bonds, links["conn_type_id"].as_array(str), strict=True,
        ) if kind == mmcif_names.METAL_COORDINATION)
        if not resolved.all():
            requested_bonds = declared_bonds
            del cif.block["struct_conn"]
    fold_input = build_fold_input_from_cif(
        cif_string=cif.serialize(),
        cif_name=name or path.stem,
        paired_msa=None,
        unpaired_msa=msas,
        template=templates,
        user_ccd=user_ccd,
        rng_seeds=rng_seeds,
    )
    missing_chains = set(atoms.chain_id) - {chain.id for chain in fold_input.chains}
    if missing_chains:
        raise ValueError(f"CIF conversion cannot represent chains with unsupported types: {sorted(map(str, missing_chains))}")
    if requested_bonds is not None or coordination_bonds:
        # Native ligand residues use 1..N even when source author IDs differ.
        ligand_numbering = {
            chain.id: {int(res_id): i + 1 for i, res_id in enumerate(dict.fromkeys(
                atoms.res_id[atoms.chain_id == chain.id]
            ))} for chain in fold_input.ligands
        }
        def native_pair(pair: tuple[folding_input.BondAtomId, folding_input.BondAtomId]) -> tuple[folding_input.BondAtomId, ...]:
            """Translate source ligand numbering into native sequence positions."""
            return tuple((chain, ligand_numbering.get(chain, {}).get(res_id, res_id), atom)
                         for chain, res_id, atom in pair)

        if requested_bonds is not None:
            fold_input = dataclasses.replace(fold_input, bonded_atom_pairs=tuple(map(native_pair, requested_bonds)))
        if coordination_bonds:
            coordination = {tuple(sorted(native_pair(pair))) for pair in coordination_bonds}
            types = tuple("metalc" if tuple(sorted(pair)) in coordination else "covale"
                          for pair in fold_input.bonded_atom_pairs)
            if types.count("metalc") != len(coordination):
                raise ValueError("Native input cannot retain every declared coordination bond")
            fold_input = dataclasses.replace(fold_input, bonded_atom_types=types)
    # Atomization changes token chemistry, not the query's amino-acid sequence.
    for chain in fold_input.protein_chains:
        sequence = list(chain._sequence)
        for code, position in chain.ptms:
            if parents.get(code) in STANDARD_AA:
                sequence[position - 1] = residue_names.PROTEIN_COMMON_THREE_TO_ONE[
                    parents[code]
                ]
        chain._sequence = "".join(sequence)
    return dataclasses.replace(fold_input, residue_type_aliases=tuple(parents.items()))
