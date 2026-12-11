import argparse
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem


# ============================================================
# 1. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Molecular library preparation using MolScrub"
)

parser.add_argument(
    "--input",
    required=True,
    help="Input molecular file: .sdf, .mol, .smi, .smiles, .cxsmiles, .csv, or .xlsx"
)

parser.add_argument(
    "--output",
    required=True,
    help="Output directory"
)

parser.add_argument(
    "--smiles",
    type=int,
    help="Zero-indexed CSV/XLSX column containing SMILES"
)

parser.add_argument(
    "--name",
    type=int,
    help="Zero-indexed CSV/XLSX column containing compound names"
)

parser.add_argument(
    "--mol_name",
    default="_Name",
    help="SDF property header containing compound names"
)

args = parser.parse_args()


# ============================================================
# 2. CONFIGURATION
# ============================================================

INPUT_FILE = Path(args.input)
OUTPUT_DIR = Path(args.output)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_SDF = OUTPUT_DIR / "enumerated_library.sdf"
FAILED_SDF = OUTPUT_DIR / "failed_molecules.sdf"
SCRUB_OUTPUT = OUTPUT_DIR / "scrubbed_intermediate.sdf"

PH = 7.4
PKA_MODEL = "etr1"

FORCE_FIELD = "mmff94s"
MAX_FF_ITER = 1000
ENERGY_THRESHOLD = 0.5

SCRUB_COMMAND = "scrub.py"


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

suffix = INPUT_FILE.suffix.lower()

SUPPORTED_FORMATS = {
    ".sdf",
    ".mol",
    ".smi",
    ".smiles",
    ".cxsmiles",
    ".csv",
    ".xlsx"
}

if suffix not in SUPPORTED_FORMATS:
    raise ValueError(
        f"Unsupported input format: {suffix}"
    )

if suffix in {".csv", ".xlsx"}:
    if args.smiles is None or args.name is None:
        raise ValueError("--smiles and --name are required for CSV/XLSX input")
    if args.smiles < 0 or args.name < 0:
        raise ValueError("--smiles and --name must be non-negative")
    if args.smiles == args.name:
        raise ValueError("--smiles and --name must select different columns")
elif args.smiles is not None or args.name is not None:
    raise ValueError("--smiles and --name are only valid for CSV/XLSX input")

def write_tabular_sdf(input_path, output_path, smiles_column, name_column):
    if input_path.suffix.lower() == ".csv":
        table = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    else:
        table = pd.read_excel(input_path, dtype=str, keep_default_na=False)

    if max(smiles_column, name_column) >= len(table.columns):
        raise ValueError(f"Requested column index is out of range for {input_path}")

    writer = Chem.SDWriter(str(output_path))
    molecule_count = 0
    try:
        for row_number, row in enumerate(
            table.itertuples(index=False, name=None),
            start=2,
        ):
            smiles = str(row[smiles_column]).strip()
            name = str(row[name_column]).strip()
            if not smiles and not name:
                continue
            if not smiles:
                raise ValueError(f"Missing SMILES at row {row_number}")
            if not name:
                raise ValueError(f"Missing compound name at row {row_number}")
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES at row {row_number}: {smiles}")
            mol.SetProp("_Name", name)
            mol.SetProp("Compound_Name", name)
            writer.write(mol)
            molecule_count += 1
    finally:
        writer.close()

    if molecule_count == 0:
        raise ValueError(f"No molecules found in {input_path}")


def run_molscrub(command):
    with tempfile.TemporaryDirectory() as temp_dir:
        if suffix in {".csv", ".xlsx"}:
            scrub_input = Path(temp_dir) / "input.sdf"
            write_tabular_sdf(INPUT_FILE, scrub_input, args.smiles, args.name)
            command[1] = str(scrub_input)
            command.extend(["--name_from_prop", "Compound_Name"])
        subprocess.run(command, check=True)

# ============================================================
# 4. MOLSCRUB COMMAND
# ============================================================

command = [
    SCRUB_COMMAND,
    str(INPUT_FILE),

    "-o",
    str(SCRUB_OUTPUT),

    "--write_failed_mols",
    str(FAILED_SDF),

    "--ph",
    str(PH),

    "--pka_model",
    PKA_MODEL,

    "--max_ff_iter",
    str(MAX_FF_ITER),

    "--ff",
    FORCE_FIELD,

    "--ring_minimize",

    "--energy_threshold",
    str(ENERGY_THRESHOLD)
]


# SDF: use specified compound-name property
if suffix == ".sdf":

    command.extend([
        "--name_from_prop",
        args.mol_name
    ])




# ============================================================
# 5. RUN MOLSCRUB
# ============================================================

print("\nRunning MolScrub...")

print("Input:", INPUT_FILE)
print("Target pH:", PH)
print("pKa model:", PKA_MODEL)
print("Force field:", FORCE_FIELD)

run_molscrub(command)

if not SCRUB_OUTPUT.is_file():
    raise FileNotFoundError("MolScrub output was not generated.")
if SCRUB_OUTPUT.stat().st_size == 0:
    column_hint = (
        f" Check that --smiles {args.smiles} selects the zero-indexed structure column."
        if suffix in {".csv", ".xlsx"}
        else ""
    )
    raise RuntimeError(f"MolScrub output is empty.{column_hint}")


# ============================================================
# 6. READ MOLSCRUB OUTPUT
# ============================================================

supplier = Chem.SDMolSupplier(
    str(SCRUB_OUTPUT),
    removeHs=False
)

molecules = []

for index, mol in enumerate(supplier):

    if mol is None:
        print(f"Warning: Invalid output record {index + 1}")
        continue

    molecules.append(mol)

if not molecules:
    raise ValueError(
        f"No valid molecules were read from MolScrub output: {SCRUB_OUTPUT}"
    )



# ============================================================
# 7. COMPOUND NAME EXTRACTION
# ============================================================

def get_compound_name(mol, index):

    # SDF: strictly use the user-specified property
    if suffix == ".sdf":

        if not mol.HasProp(args.mol_name):
            raise ValueError(
                f"Missing compound name property: "
                f"{args.mol_name}"
            )

        return mol.GetProp(args.mol_name)

    # Other formats: use MolScrub-generated name
    if mol.HasProp("_Name"):
        return mol.GetProp("_Name")

    return f"Compound_{index + 1}"


# ============================================================
# 8. STEREOCHEMISTRY ASSIGNMENT
# ============================================================

def get_stereo_label(mol):

    mol = Chem.Mol(mol)

    Chem.AssignStereochemistry(
        mol,
        cleanIt=True,
        force=True
    )

    centers = Chem.FindMolChiralCenters(
        mol,
        includeUnassigned=True,
        includeCIP=True
    )

    if not centers:
        return ""

    labels = []

    for atom_idx, cip in centers:

        if cip not in ("R", "S"):
            labels.append("UNASSIGNED")
        else:
            labels.append(cip)

    return "".join(labels)


# ============================================================
# 9. CANONICAL SMILES
# ============================================================

def get_smiles(mol):

    mol_no_h = Chem.RemoveHs(
        Chem.Mol(mol)
    )

    return Chem.MolToSmiles(
        mol_no_h,
        canonical=True,
        isomericSmiles=True
    )


# ============================================================
# 10. FORMAL CHARGE
# ============================================================

def get_charge(mol):

    return Chem.GetFormalCharge(mol)


# ============================================================
# 11. STATE SORTING
# ============================================================

def state_sort_key(mol):

    return (
        abs(get_charge(mol)),
        get_charge(mol),
        get_smiles(mol)
    )


# ============================================================
# 12. SAFE COMPOUND NAMES
# ============================================================

def safe_name(name):

    name = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        name
    )

    return name.strip()


# ============================================================
# 13. GROUP STATES BY ORIGINAL COMPOUND
# ============================================================

compound_states = defaultdict(list)

for index, mol in enumerate(molecules):

    compound_name = get_compound_name(
        mol,
        index
    )

    compound_states[compound_name].append(mol)


# ============================================================
# 14. REMOVE DUPLICATE STATES
# ============================================================

for compound_name in compound_states:

    unique_states = {}

    for mol in compound_states[compound_name]:

        smiles = get_smiles(mol)

        if smiles not in unique_states:

            unique_states[smiles] = mol

    compound_states[compound_name] = list(
        unique_states.values()
    )


# ============================================================
# 15. WRITE CONSOLIDATED SDF LIBRARY
#     ALL STATES OF EACH COMPOUND TOGETHER
# ============================================================

writer = Chem.SDWriter(
    str(OUTPUT_SDF)
)

total_output = 0

# Alphabetical ordering of original compounds
for compound_name in sorted(compound_states):

    states = compound_states[compound_name]

    print("\nProcessing:", compound_name)

    # Sort states within each compound
    states.sort(
        key=state_sort_key
    )

    clean_name = safe_name(compound_name)

    # Independent state numbering per compound
    for state_idx, mol in enumerate(states, start=1):

        stereo = get_stereo_label(mol)

        charge = get_charge(mol)

        smiles = get_smiles(mol)

        # ----------------------------------------
        # R/S NOMENCLATURE
        # ----------------------------------------

        prefix = (
            f"{stereo}_"
            if stereo
            else ""
        )

        record_name = (
            f"{prefix}{clean_name}_"
            f"state{state_idx:03d}"
        )

        # ----------------------------------------
        # SDF METADATA
        # ----------------------------------------

        mol.SetProp(
            "_Name",
            record_name
        )

        mol.SetProp(
            "Original_Compound",
            compound_name
        )

        mol.SetProp(
            "Stereochemistry",
            stereo if stereo else "ACHIRAL"
        )

        mol.SetProp(
            "State_Number",
            str(state_idx)
        )

        mol.SetProp(
            "Formal_Charge",
            str(charge)
        )

        mol.SetProp(
            "Protonation_pH",
            str(PH)
        )

        mol.SetProp(
            "Force_Field",
            FORCE_FIELD
        )

        mol.SetProp(
            "Canonical_SMILES",
            smiles
        )

        # ----------------------------------------
        # WRITE RECORD
        # ----------------------------------------

        writer.write(mol)

        total_output += 1

        print("Added:", record_name)


writer.close()


# ============================================================
# 16. REMOVE INTERMEDIATE OUTPUT
# ============================================================

SCRUB_OUTPUT.unlink(
    missing_ok=True
)


# ============================================================
# 17. FINAL REPORT
# ============================================================

print("\n========================================")

print("MOLSCRUB LIBRARY PREPARATION COMPLETED")

print("========================================")

print("Input:", INPUT_FILE)

print("Generated states:", total_output)

print("Target pH:", PH)

print("pKa model:", PKA_MODEL)

print("Force field:", FORCE_FIELD)

print("Maximum FF iterations:", MAX_FF_ITER)

print("Output library:", OUTPUT_SDF)

print("Failed molecules:", FAILED_SDF)

print("========================================")
