#!/usr/bin/env python

from time import time
t_start = time()
from meeko import MoleculePreparation
from meeko import PDBQTWriterLegacy
from meeko import PDBQTMolecule
from meeko import RDKitMolCreate
from meeko import Polymer
from meeko import gridbox
from meeko import pdbutils
try:
    from ringtail import RingtailCore
    _got_ringtail = True
except ImportError as err:
    _got_ringtail = False
    _ringtail_import_err = err
import re
import argparse
import contextlib
import json
import logging
from dataclasses import dataclass
from socket import gethostname
from os import linesep
from os import getcwd
from os import chdir
import numpy as np
import pathlib
import subprocess
import sys
import tempfile
import shutil
from functools import partial

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdMolInterchange
from rdkit.Chem import AllChem
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

def safe_filename(name):
    """Convert arbitrary ligand IDs into filesystem-safe filenames."""
    return re.sub(r'[^A-Za-z0-9_.-]+', "_", str(name))

class CSVMolSupplier:
    def __init__(self, csvfile, name_from_prop=None):
        self.df = pd.read_csv(csvfile)

        cols = {c.lower().strip(): c for c in self.df.columns}

        if "smiles" not in cols:
            raise ValueError(
                "CSV must contain a column named 'SMILES' (case-insensitive)."
            )

        self.scol = cols["smiles"]
        self.name_from_prop = name_from_prop
        self.name_prop_col = None

        if self.name_from_prop is not None:
            lookup = self.name_from_prop.lower().strip()
            if lookup not in cols:
                raise ValueError(
                    "CSV must contain a column named '%s' (case-insensitive) when using --name_from_prop"
                    % self.name_from_prop
                )
            self.name_prop_col = cols[lookup]
        else:
            if "id" not in cols:
                raise ValueError(
                    "CSV must contain a column named 'ID' (case-insensitive)."
                )
            self.idcol = cols["id"]

        self.i = 0
    def reset(self): self.i=0
    def __iter__(self): self.i=0; return self
    def __next__(self):
        while self.i<len(self.df):
            row=self.df.iloc[self.i]; self.i+=1
            mol=Chem.MolFromSmiles(str(row[self.scol]).strip())
            if mol is None: continue
            mol=Chem.AddHs(mol)
            p=AllChem.ETKDGv3(); p.randomSeed=0xf00d
            if AllChem.EmbedMolecule(mol,p)!=0: continue
            if AllChem.MMFFHasAllMoleculeParams(mol): AllChem.MMFFOptimizeMolecule(mol)
            else: AllChem.UFFOptimizeMolecule(mol)
            if self.name_from_prop is not None:
                title = str(row[self.name_prop_col]).strip()
                mol.SetProp(self.name_from_prop, title)
                mol.SetProp("_Name", title)
            else:
                mol.SetProp("_Name", str(row[self.idcol]).strip())
            return mol
        raise StopIteration


@contextlib.contextmanager
def temporary_directory(suffix=None, prefix=None, dir=None, clean=True):
    """Create and enter a temporary directory; used as context manager."""
    temp_dir = tempfile.mkdtemp(suffix, prefix, dir)
    cwd = getcwd()
    chdir(temp_dir)
    try:
        yield temp_dir
    finally:
        chdir(cwd)
        if clean:
            shutil.rmtree(temp_dir)

def call(cmds, **kwargs):
    t0 = time()
    logger.info(f"subprocess run: {cmds}")
    process = subprocess.run(cmds, capture_output=True, text=True, **kwargs)
    for line in process.stdout.splitlines():
        logger.info(line)
    for line in process.stderr.splitlines():
        logger.error(line)
    logger.info(f"process completed with returncode: {process.returncode}")
    return time() - t0

class MolSupplier:
    """wraps other suppliers (e.g. Chem.SDMolSupplier) to change non-integer
        molecule names to integers, and to set rdkit mol names from properties
    """

    def __init__(self, supplier, name_from_prop=None, rename_to_int=False, nr_digits=10):
        self.supplier = supplier
        self.name_from_prop = name_from_prop
        self.rename_to_int = rename_to_int
        self.nr_digits = nr_digits
        self.names = {}
        self.counter = 0
        
    def __iter__(self):
        self.supplier.reset()
        return self

    def __next__(self):
        mol = self.supplier.__next__()
        if mol is None:
            return mol
        if self.name_from_prop:
            name = mol.GetProp(self.name_from_prop)
            mol.SetProp("_Name", name)
        if self.rename_to_int:
            name = mol.GetProp("_Name")
            newname = self._rename(name)
            mol.SetProp("_Name", newname)
        return mol
        
    def _rename(self, name):
        """rename if name is not an integer, or a sequence of alphabet chars
            followed by an integer."""

        # special case for Enamine's molecules
        if name.startswith("PV-") and name[3:].isdigit():
            return "PV" + name[3:] # remove dash from Enamine's PV-000000000000
        is_good = False
        if name.isalnum():
            # make sure all letters preceed the decimals, no mix
            is_good = True
            num_started = False
            for c in name:
                num_started |= c.isdecimal()
                if num_started and not c.isdecimal():
                    is_good = False
                    break
        if is_good:
            return name
        
        self.counter += 1
        #if name in self.names:
        #    raise RuntimeError("repeated molecule name: %s" % name)
        #self.names[name] = self.counter
        self.names[self.counter] = name
        tmp = "RN%0" + "%d" % self.nr_digits + "d"
        return tmp % self.counter

def get_parameter_text(vdw, hb, elec, dsolv):
    txt =  f"FE_coeff_vdW    {vdw:.4f}\n"
    txt += f"FE_coeff_hbond  {hb:.4f}\n"
    txt += f"FE_coeff_estat  {elec:.4f}\n"
    txt += f"FE_coeff_desolv {dsolv:.4f}\n"
    return txt

def create_gpf_dir(gpf_text, dest_folder, new_gpf_fn, vdw, hb, elec, dsolv):
    p = pathlib.Path(dest_folder)
    p.mkdir(exist_ok=True)
    weights_filename = "weights.dat"
    weights_text = get_parameter_text(vdw, hb, elec, dsolv)
    with open(p / weights_filename, "w") as f:
        f.write(weights_text)
    gpf_text = f"parameter_file {weights_filename}" + "\n" + gpf_text
    with open(p / new_gpf_fn, "w") as f:
        f.write(gpf_text)
    return

def wrap_autogrid(
    rec_path, box_center, box_size, dest_folder, grid_spacing, autogrid_path,
    rec_types, lig_types,
    vdw=0.1662, hb=0.1209, elec=0.1406, dsolv=0.1322,
):
    rec_fn = pathlib.Path(rec_path).name
    gpf_string, _npts = gridbox.get_gpf_string(
        box_center,
        box_size,
        rec_fn,
        rec_types,
        lig_types,
        dielectric=-42,
        smooth=0.5, 
        spacing=grid_spacing,
        ff_param_fname=None,
    )
    create_gpf_dir(gpf_string, dest_folder, "autogrid.gpf", vdw, hb, elec, dsolv)
    if len(pathlib.Path(rec_path).parents) > 1:
        shutil.copy(rec_path, str(pathlib.Path(dest_folder) / rec_fn))
    cmds = [autogrid_path, "-p", "autogrid.gpf", "-l", "autogrid.glg"]

    call(cmds, cwd=dest_folder)

    #fld_fn = [fn for fn in pathlib.Path(f"grids_{term.replace('ad4_', '')}").glob("*.maps.fld")]
    fld_fn = [fn for fn in pathlib.Path(dest_folder).glob("*.maps.fld")]
    if len(fld_fn) != 1:
        raise RuntimeError("expected 1 file eding with .maps.fld, got {len(fld_fn)=} {fld_fn=}")
    maps_fn = str(fld_fn[0]).replace(".maps.fld", "")
    return maps_fn

def _get_types_from_pdbqt(fname):
    atypes = set()
    with open(fname) as f:
        for line in f:
            is_atom = line.startswith("ATOM") or line.startswith("HETATM")
            if not is_atom:
                continue
            atype = line[77:].strip()
            atypes.add(atype)
    return atypes

def get_positions_from_molecule_file(filename):
    ext = filename.split('.')[-1].lower()

    suppliers = {
        "pdb": None,
        "mol": Chem.MolFromMolFile,
        "mol2": Chem.MolFromMol2File,
        "sdf": Chem.SDMolSupplier,
        "pdbqt": None,
    }

    if ext not in suppliers:
        print("File type given to --box_enveloping must be [.pdb/.mol/.mol2/.sdf/.pdbqt]")
        sys.exit(2)

    if ext == "pdb":
        pdbstr = pdbutils.strip_altloc_from_pdb_file(filename)
        mol = Chem.MolFromPDBBlock(
            pdbstr,
            removeHs=False,
            sanitize=False,
        )

    elif ext == "sdf":
        mol = next(
            Chem.SDMolSupplier(
                filename,
                removeHs=False,
                sanitize=False,
            )
        )

    elif ext == "pdbqt":
        pdbqtmol = PDBQTMolecule.from_file(filename)
        mols = RDKitMolCreate.from_pdbqt_mol(pdbqtmol)

        if not mols:
            raise ValueError(f"No molecule found in '{filename}'")

        # from_pdbqt_mol() returns a list
        mol = mols[0]

    else:
        mol = suppliers[ext](
            filename,
            removeHs=False,
            sanitize=False,
        )

    if mol is None:
        raise ValueError(f"Failed to read molecule from '{filename}'")

    return mol.GetConformer().GetPositions()


def parse_box(text):
    center_x = None
    center_y = None
    center_z = None
    size_x = None
    size_y = None
    size_z = None
    spacing = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("center_x"):
            center_x = float(line.split("=")[1])
        elif line.startswith("center_y"):
            center_y = float(line.split("=")[1])
        elif line.startswith("center_z"):
            center_z = float(line.split("=")[1])
        elif line.startswith("size_x"):
            size_x = float(line.split("=")[1])
        elif line.startswith("size_y"):
            size_y = float(line.split("=")[1])
        elif line.startswith("size_z"):
            size_z = float(line.split("=")[1])
        elif line.startswith("spacing"):
            spacing = float(line.split("=")[1])
    center = (center_x, center_y, center_z)
    size = (size_x, size_y, size_z)
    return center, size, spacing


def get_ref_mol(ref_lig_path):
    ext = ref_lig_path.split('.')[-1]
    if ext == 'pdb':
        ref_lig_path = pathlib.Path(ref_lig_path).resolve()
        ref_mol = Chem.MolFromPDBFile(str(ref_lig_path), removeHs=True, sanitize=False)
    elif ext == 'sdf':
        ref_lig_path = pathlib.Path(ref_lig_path).resolve()
        supplier = Chem.SDMolSupplier(str(ref_lig_path), removeHs=True, sanitize=False)
        ref_mol = next(supplier)
    return ref_mol


def get_box_info(ref_ligand, padding):
    ref_mol = get_ref_mol(ref_ligand)
    p = ref_mol.GetConformer().GetPositions()
    minapex = np.min(p, 0) - padding
    maxapex = np.max(p, 0) + padding
    size = maxapex - minapex
    center = (minapex + maxapex) / 2
    print(f"computed {size=} from {padding=}, {center=}")
    return center, size

def grid_usage_error():
    print("use one of these combinations:")
    print(f"    1) --box_enveloping                 (will pad with {DEFAULT_PADDING} Angstrom)")
    print(f"    2) --box_enveloping and --padding")
    print(f"    3) --box_enveloping and --size")
    print(f"    4) --box")
    print(f"    5) --box and --size            (to override size in --box)")
    print(f"    6) --maps")
    print(f"    7) --center and --size")
    sys.exit(2)
    return


def parse_and_validate_args():
    DEFAULT_SPACING = 0.375
    DEFAULT_PADDING = 10
    
    parser = argparse.ArgumentParser(description="Run AutoDock-GPU from SDF to SQLite")
    
    parser.add_argument("-l", "--ligands", help="input filename (.sdf), (.csv with smiles, id)", required=True)
    parser.add_argument("-r", "--receptor", help="receptor input: .pdb (prepared via mk_prepare_receptor.py), .pdbqt, or Meeko Polymer .json", required=True)
    parser.add_argument("-m", "--maps", help="base filename of grid maps")
    parser.add_argument("--flexible_amides", action="store_true")
    parser.add_argument("--out_db", help="output sqlite3 filename (.sqlite3/.db)")
    parser.add_argument("--size", help="size of search space (grid maps)", type=float, nargs=3)
    parser.add_argument("--center", help="center of search space (grid maps)", type=float, nargs=3)
    parser.add_argument("--spacing", help=f"distance between grid points (default: {DEFAULT_SPACING} Angstrom)", type=float)
    parser.add_argument('-b', '--box', help="filename of box config with box size and center")
    parser.add_argument("--padding", help=f"space between reference ligand and box (default: {DEFAULT_PADDING})", type=float)
    parser.add_argument("--box_enveloping", help="Box will envelop atoms in this file [.sdf .mol .mol2 .pdb .pdbqt]")
    parser.add_argument('--ref_ligand', help="reference ligand to define box center [.sdf/.pdb]")
    parser.add_argument("--output_dir", help="directory to write output files in", required=True)
    parser.add_argument("--write_sdf", help="write docking results to SDF", action="store_true")
    parser.add_argument("--name_from_prop", help="set input molecule name from RDKit/SDF property or CSV column")
    parser.add_argument("--chunk_size", type=int, default=0)
    parser.add_argument("--executable", help="Path to the docking executable. If omitted, a default path is chosen for --engine")
    parser.add_argument("--engine", choices=["adgpu", "unidock"], default="adgpu",
                        help="choose docking engine")
    parser.add_argument("--num_poses", type=int, default=1,
                        help="docking runs/modes and maximum poses to write per ligand")

    # parser.add_argument("--scoring", choices=["ad4", "gnina"])
    args = parser.parse_args()
    if args.num_poses < 1:
        parser.error("--num_poses must be a positive integer")
    if args.chunk_size <= 0:
        args.chunk_size = sys.maxsize
    if not args.write_sdf:
        logger.info(f"Setting args.write_sdf = True")
        args.write_sdf = True
    
    if args.executable is None:
        engine_paths = {
            "adgpu": "/opt/AutoDock-GPU/bin/autodock_gpu_128wi",
            "unidock": "/opt/UniDock/bin/unidock",
        }
        args.executable = engine_paths[args.engine]

    if not pathlib.Path(args.executable).exists():
        print(f"{args.executable} does not exist")
        sys.exit(2)

    #if args.engine == "adgpu" and args.scoring == "vina":
    #    print("adgpu supports only ad4 scoring")
    #    sys.exit(2)

    #if args.engine == "unidock" and scoring == "ad4":
    #    print("unidock supports ad4 scoring but we need to test that code path")
    #    sys.exit(3)
    
    executable = str(pathlib.Path(args.executable).resolve())
    
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.MolProps |
                                    Chem.PropertyPickleOptions.PrivateProps)
    RDLogger.DisableLog("rdApp.*")
    
    output_dir = pathlib.Path(args.output_dir).resolve()
    output_dir.mkdir(exist_ok=True, parents=True)
    
    nr_box_options = 0
    nr_box_options += int(args.box_enveloping is not None)
    nr_box_options += int(args.box is not None)
    nr_box_options += int(args.center is not None)
    if nr_box_options != 1:
        grid_usage_error()
    if args.padding is not None and args.box_enveloping is None:
        print("--padding requires --box_enveloping")
        grid_usage_error()
    if args.center is not None and args.size is None:
        print("--center requires --size")
        grid_usage_error()
    if args.size is not None and (args.box_envelopping is None and args.center is None):
        print("--size requires either --center or --box_enveloping or --box")
        grid_usage_error()
    if args.size is not None and args.padding is not None:
        print("can't use both --size and --padding")
        grid_usage_error()
    
    spacing = DEFAULT_SPACING
    if args.box is not None:
        with open(args.box) as f:
            txt = f.read()
        center, size, spacing_from_box = parse_box(txt)
        if spacing_from_box is not None:
            spacing = spacing_from_box
        if args.spacing is not None:
            spacing = args.spacing
        if args.size is not None:
            size = args.size
    elif args.center is not None:
        center = args.center
        size = args.size
    elif args.box_enveloping is not None:
        padding = DEFAULT_PADDING if args.padding is None else args.padding
        positions = get_positions_from_molecule_file(args.box_enveloping)
        center, size = gridbox.calc_box(positions, padding)
        if args.size is not None:
            size = args.size
    else:
        print("logic error in determining where box size/center is coming from, please report on github")
        sys.exit(1)

    if args.out_db is not None:
        if not _got_ringtail:
            raise ImportError from _ringtail_import_err
        rtc = RingtailCore(str(pathlib.Path(args.out_db).resolve()))
        rtc.save_receptor(args.receptor)  # TODO JSON?
        rt_logger = logging.getLogger("ringtail")
        rt_logger.setLevel("WARNING")

    return args, executable, center, size, spacing, output_dir

def write_pdbqt(mol, mk_prep, fn):
    t0 = time()
    mol = Chem.AddHs(mol, addCoords=True)
    molsetups = mk_prep.prepare(mol)
    if len(molsetups) != 1:
        raise RuntimeError(
            f"Expected one Meeko setup for {mol.GetProp('_Name')!r}, got {len(molsetups)}"
        )
    molsetup = molsetups[0]
    lig_pdbqt, is_ok, err = PDBQTWriterLegacy.write_string(molsetup)
    if not is_ok:
        raise RuntimeError(f"Failed to write PDBQT for {mol.GetProp('_Name')!r}: {err}")
    with open(fn, "w") as f:
        f.write(lig_pdbqt)
    return time() - t0


def polymer_to_pdbqt(polymer_filename, mk_prep):
    suffix = pathlib.Path(polymer_filename).suffix.lower()
    if suffix == ".pdb":
        with tempfile.TemporaryDirectory() as temp_dir:
            output_filename = pathlib.Path(temp_dir) / "receptor.pdbqt"
            subprocess.run(
                [
                    "mk_prepare_receptor.py",
                    "--read_pdb",
                    polymer_filename,
                    "--write_pdbqt",
                    str(output_filename),
                ],
                check=True,
            )
            return output_filename.read_text()
    if suffix != ".json":
        raise ValueError(f"Unsupported receptor format for Meeko conversion: {suffix}")
    tj = time()
    with open(polymer_filename) as f:
        json_str = f.read()
    polymer = Polymer.from_json(json_str)

    t_mk_rec = time()
    logger.info(f"time(load polymer): loaded receptor ms={1000*(t_mk_rec-tj):.3f}")
    polymer.parameterize(mk_prep)
    logger.info(f"time(mk_prep rec): ms={1000*(time()-t_mk_rec):.3f}")
    pdbqt_tuple = PDBQTWriterLegacy.write_from_polymer(polymer)
    rigid_pdbqt, flex_dict = pdbqt_tuple
    if flex_dict:
        raise NotImplementedError("receptor has flexres, which are not passed along yet")
    return rigid_pdbqt

def write_box(center, size, fn):
    with open(fn, "w") as f:
        f.write(f"center_x = {center[0]}\n")
        f.write(f"center_y = {center[1]}\n")
        f.write(f"center_z = {center[2]}\n")
        f.write(f"size_x = {size[0]}\n")
        f.write(f"size_y = {size[1]}\n")
        f.write(f"size_z = {size[2]}\n")
    return

@dataclass
class Info:
    lig_counter = 0
    out_mol_counter = 0
    output_time = 0.0
    total_dock_time = 0.0
    total_engine_time = 0.0
    total_mk_lig_time = 0.0
    mol_none_counter = 0

def unidock_wrap(executable, ligs=None, num_poses=1):
    lig_fns = [str(p) for p in pathlib.Path("ligs/").glob("*.pdbqt")]
    lig_fns_str = " ".join(lig_fns)
    with open("ligand_filenames", "w") as f:
        f.write(lig_fns_str + "\n")
    cmds = [
        executable,
        "--receptor",
        "receptor.pdbqt",
        "--config",
        "box.txt",
        "--ligand_index",
        "ligand_filenames",
        "--dir",
        "output/",
        "--num_modes",
        str(num_poses),
    ]
    t = call(cmds)
    return t

class ADGPUWrap:
    def __init__(self, nrun=None):
        self.nrun = nrun
    def __call__(self, executable, ligs=None):
        # ADGPU expects a directory of ligands; ignore ligs list and use ligs/ (already prepared)
        cmds = [executable, "-B", "ligs/", "-N", "output/", "-M", "receptor.maps.fld", "-C", "1"]
        if self.nrun is not None:
            cmds += ["--nrun", str(int(self.nrun))]
        t = call(cmds)
        return t

def process_output_dlg(sdf_writer, key):
    t0 = time()
    out_mol_counter = 0
    for dlgfn in pathlib.Path("output/").glob("*.dlg"):
        logger.info(f"adding {dlgfn} to results")
        with open(dlgfn) as f:
            dlg_text = f.read()
        name = str(dlgfn.name).replace(".dlg", "")
        pdbqt_mol = PDBQTMolecule(dlg_text, name=name, is_dlg=True, skip_typing=True)
        output_rdmol = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)[0] # ignore sidechains
        output_rdmol.SetDoubleProp(key, pdbqt_mol[0].score)
        output_rdmol.SetProp("_Name", name)
        sdf_writer.write(output_rdmol)
        out_mol_counter += 1
    return time() - t0, out_mol_counter

def process_output_pdbqt(sdf_writer, key, num_poses=1):
    t0 = time()
    out_mol_counter = 0
    for ofn in pathlib.Path("output/").glob("*.pdbqt"):
        logger.info(f"adding {ofn} to results")
        with open(ofn) as f:
            text = f.read()
        name = str(ofn.name).replace(".pdbqt", "")
        pdbqt_mol = PDBQTMolecule(text, name=name, is_dlg=False, skip_typing=True)
        pose_count = min(pdbqt_mol._pose_data["n_poses"], num_poses)
        for output_rdmol in RDKitMolCreate.from_pdbqt_mol(pdbqt_mol):
            if output_rdmol is None:
                continue
            for pose_id in range(min(output_rdmol.GetNumConformers(), pose_count)):
                output_rdmol.SetDoubleProp(key, pdbqt_mol[pose_id].score)
                output_rdmol.SetProp("_Name", name)
                output_rdmol.SetProp("Pose_ID", str(pose_id + 1))
                output_rdmol.SetProp("Total_Poses", str(pose_count))
                sdf_writer.write(output_rdmol, confId=pose_id)
                out_mol_counter += 1
    return time() - t0, out_mol_counter

def write_extended_sdf(outdir, chunk_names, ext_writer, score_key, num_poses=1):
    """Write up to the requested number of lowest-energy poses per ligand."""
    for name in chunk_names:
        dlg_file = outdir / f"{name}.dlg"
        if not dlg_file.exists():
            continue

        pmol = PDBQTMolecule.from_file(str(dlg_file), is_dlg=True, skip_typing=True)
        rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)

        # Exact key from Meeko's PDBQTMolecule._pose_data
        free_energies = pmol._pose_data.get("free_energies", [])

        poses = []
        pose_index = 0
        for rdmol in rdmols:
            if rdmol is not None:
                for conf_id in range(rdmol.GetNumConformers()):
                    score = float(free_energies[pose_index]) if pose_index < len(free_energies) else None
                    poses.append((score, pose_index, rdmol, conf_id))
                    pose_index += 1

        poses.sort(key=lambda pose: (pose[0] is None, pose[0] if pose[0] is not None else pose[1]))
        selected_poses = poses[:num_poses]
        for pose_id, (score, _, rdmol, conf_id) in enumerate(selected_poses, start=1):
            rdmol.SetProp("_Name", name)
            rdmol.SetProp("Pose_ID", str(pose_id))
            rdmol.SetProp("Total_Poses", str(len(selected_poses)))
            if score is not None:
                rdmol.SetProp(score_key, f"{score:.2f}")
            ext_writer.write(rdmol, confId=conf_id)

def write_best_poses(all_poses_file, best_poses_file, score_key):
    best_poses = {}
    for mol in Chem.SDMolSupplier(str(all_poses_file), removeHs=False):
        if mol is None:
            continue
        if not mol.HasProp(score_key):
            raise ValueError(f"{all_poses_file} contains a pose without {score_key}")

        score = mol.GetDoubleProp(score_key)
        name = mol.GetProp("_Name")
        if name not in best_poses or score < best_poses[name][0]:
            best_poses[name] = (score, mol)

    writer = Chem.SDWriter(str(best_poses_file))
    try:
        for _, mol in best_poses.values():
            writer.write(mol)
    finally:
        writer.close()

def run(dock_func, executable, mol_supplier, mk_prep, process_output, score_key, info, args, output_dir):
    counter = 0
    chunk_names = []
    ligsdir = pathlib.Path("ligs/")
    ligsdir.mkdir(exist_ok=True)
    outdir = pathlib.Path("output/")
    outdir.mkdir(exist_ok=True)

    # Check if --name_from_prop is provided in args
    name_prop = getattr(args, "name_from_prop", None)

    for mol in mol_supplier:
        if mol is None:
            info.mol_none_counter += 1
            continue

        # Use exact property specified by --name_from_prop, fallback to _Name
        if name_prop and mol.HasProp(name_prop):
            name = str(mol.GetProp(name_prop)).strip()
            mol.SetProp("_Name", name)
        else:
            name = str(mol.GetProp("_Name")).strip()

        chunk_names.append(name)

        # prepare ligand PDBQT file (ADGPU and UniDock use PDBQT)
        ext = ".pdbqt"
        fn = ligsdir / f"{name}{ext}"
        t_mk_lig = write_pdbqt(mol, mk_prep, fn)
        info.total_mk_lig_time += t_mk_lig
        counter += 1
        info.lig_counter += 1

        if counter == args.chunk_size:
            t = dock_func(executable)
            info.total_engine_time += t
            info.total_dock_time += t

            if args.write_sdf:
                first_id = safe_filename(chunk_names[0])
                last_id = safe_filename(chunk_names[-1])
                all_poses_file = output_dir / f"{first_id}_{last_id}_all_poses.sdf"
                if score_key == "ADGPUScore":
                    writer = Chem.SDWriter(str(all_poses_file))
                    try:
                        write_extended_sdf(
                            outdir,
                            chunk_names,
                            writer,
                            score_key,
                            args.num_poses,
                        )
                    finally:
                        writer.close()
                else:
                    writer = Chem.SDWriter(str(all_poses_file))
                    try:
                        t, c = process_output(writer, score_key, args.num_poses)
                        info.output_time += t
                        info.out_mol_counter += c
                    finally:
                        writer.close()
                write_best_poses(
                    all_poses_file,
                    output_dir / f"{first_id}_{last_id}_best_poses.sdf",
                    score_key,
                )

            # reset for next chunk
            counter = 0
            chunk_names = []
            shutil.rmtree(str(ligsdir))
            ligsdir.mkdir(exist_ok=True)
            shutil.rmtree(str(outdir))
            outdir.mkdir(exist_ok=True)

    # final docking run only if there are leftover ligands
    if counter > 0:
        lig_paths = [str(ligsdir / f"{n}{ext}") for n in chunk_names]
        t = dock_func(executable, lig_paths)
        info.total_engine_time += t
        info.total_dock_time += t

        # final SDF writes for leftovers
        if args.write_sdf:
            first_id = safe_filename(chunk_names[0])
            last_id = safe_filename(chunk_names[-1])
            all_poses_file = output_dir / f"{first_id}_{last_id}_all_poses.sdf"
            if score_key == "ADGPUScore":
                writer = Chem.SDWriter(str(all_poses_file))
                try:
                    write_extended_sdf(
                        outdir,
                        chunk_names,
                        writer,
                        score_key,
                        args.num_poses,
                    )
                finally:
                    writer.close()
            else:
                writer = Chem.SDWriter(str(all_poses_file))
                try:
                    t, c = process_output(writer, score_key, args.num_poses)
                    info.output_time += t
                    info.out_mol_counter += c
                finally:
                    writer.close()
            write_best_poses(
                all_poses_file,
                output_dir / f"{first_id}_{last_id}_best_poses.sdf",
                score_key,
            )

            logger.info(f"time(output): nr={info.out_mol_counter} SDF write ms={1000*info.output_time:.3f}")

    return

def main(args, executable, center, size, spacing, output_dir):
    global logger
    logger = logging.getLogger()
    logger.setLevel("INFO")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    h = logging.StreamHandler()
    h.setFormatter(formatter)
    logger.addHandler(h)

    h = logging.FileHandler(output_dir / "log.txt", mode="w")
    formatter2 = logging.Formatter("%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s", datefmt='%Y-%m-%d %H:%M:%S')
    h.setFormatter(formatter2)
    logger.addHandler(h)
    logger.info(f"hostname: {gethostname()}")

    sdf_writer = None

    if args.ligands.lower().endswith(".csv"):
        mol_supplier = CSVMolSupplier(args.ligands, name_from_prop=args.name_from_prop)
    else:
        mol_supplier = Chem.SDMolSupplier(args.ligands, removeHs=False)
    if args.name_from_prop and not args.ligands.lower().endswith(".csv"):
        mol_supplier = MolSupplier(mol_supplier, name_from_prop=args.name_from_prop)
    
    # prepare ligand pdbqt
    mk_prep = MoleculePreparation(flexible_amides=args.flexible_amides)
    
    info = Info()
    
    rec_fn = str(pathlib.Path(args.receptor).resolve())
    with temporary_directory(clean=True) as tmpdir:
        logger.info(f"{tmpdir=}")
        if pathlib.Path(rec_fn).suffix.lower() in {".json", ".pdb"}:
            rigid_pdbqt = polymer_to_pdbqt(rec_fn, mk_prep)
            with open("receptor.pdbqt", "w") as f:
                f.write(rigid_pdbqt)
        else:
            shutil.copy(rec_fn, "receptor.pdbqt") 
    
        if args.engine == "unidock":
            logger.info("Writing box.txt")
            write_box(center, size, "box.txt")
            mk_prep = MoleculePreparation(
                flexible_amides=args.flexible_amides,
                charge_model="zero",
            )
            run(
                partial(unidock_wrap, num_poses=args.num_poses),
                executable,
                mol_supplier,
                mk_prep,
                process_output_pdbqt,
                "unidock_score",
                info,
                args,
                output_dir,
            )
        else:
            adgpu_wrap = ADGPUWrap(args.num_poses)
            rectypes = _get_types_from_pdbqt("receptor.pdbqt")
            ligtypes = ["HD", "C", "A", "N", "NA", "OA", "F", "P", "SA", "S", "Cl", "Br", "I", "Si"]
            t0 = time()
            maps_fn = wrap_autogrid(
                "receptor.pdbqt",
                center,
                size,
                tmpdir,
                spacing,
                "autogrid4",
                rec_types=rectypes,
                lig_types=ligtypes,
            ) 
            info.total_engine_time = time() - t0
            logger.info(f"time(autogrid): ms={1000*(info.total_engine_time):.3f}")
            run(adgpu_wrap, executable, mol_supplier, mk_prep, process_output_dlg, "ADGPUScore", info, args, output_dir)
    
    logger.info(f"{info.mol_none_counter=}")
    logger.info(f"time(mk_prep ligs): nr={info.lig_counter} ms={1000*info.total_mk_lig_time:.3f}")
    logger.info(f"time(engine): includes docking and map creation ms={1000*info.total_engine_time:.3f}")
    logger.info(f"time(dock): ms={1000*info.total_dock_time:.3f}")
    logger.info(f"time(total): total time in main script ms={1000*(time() - t_start):.3f}")
    return 0


if __name__ == "__main__":
    args, executable, center, size, spacing, output_dir = parse_and_validate_args()
    main(args, executable, center, size, spacing, output_dir)
