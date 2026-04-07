import os
import subprocess
import numpy as np
from rdkit import Chem

from molevogen.molevo.optimization.tartarus.docking import (
    run_docking_6y2f,
    check_energy,
    generate_unique_file_name,
    run_docking_4lde,
    run_docking_1syh,
)
from ..tartarus.filter_ import process_molecule

from .base import EvaluationFunction


class MolecularDocking(EvaluationFunction):
    """Molecular Docking"""

    def __init__(self):
        super(MolecularDocking, self).__init__(
            maximize=False, worst_fitness=0.0)

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        mol = Chem.MolFromSmiles(candidate)
        return self.calculateDockingScoreGNINA(mol)

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for mol in listMols:
            if mol:
                listScore.append(self.calculateDockingScoreGNINA(mol))
            else:
                listScore.append(self.worst_fitness)

        return listScore

    def get_score_from_file(self, file_path):
        score = 'NaN'
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                if line.startswith('> <minimizedAffinity>'):
                    score = lines[i+1].strip('\n')
                    break
        return score

    def calculateDockingScoreGNINA(self, candidate):
        '''Candidate is a Mol instance from Rdkit'''
        ROOT_DIR = os.path.dirname(__file__)

        try:
            Chem.rdmolfiles.SDWriter(
                '{0}mol.sdf'.format(ROOT_DIR)).write(candidate)
            os.system(
                'gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r2_front.txt -o {0}front.sdf --cnn_scoring none'.format(ROOT_DIR))
            os.system(
                'gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r3_inside.txt -o {0}inside.sdf --cnn_scoring none'.format(ROOT_DIR))
            os.system(
                'gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r2_back.txt -o {0}back.sdf --cnn_scoring none'.format(ROOT_DIR))
            f_score = self.get_score_from_file(
                '{0}front.sdf'.format(ROOT_DIR))
            i_score = self.get_score_from_file(
                '{0}inside.sdf'.format(ROOT_DIR))
            b_score = self.get_score_from_file(
                '{0}back.sdf'.format(ROOT_DIR))
            result = [float(f_score), float(i_score), float(b_score)]

            return min(result)

        except Exception:
            return self.worst_fitness

    def method_str(self):
        return "Molecular Docking"


class DockingTartarus(EvaluationFunction):
    """Molecular Docking"""

    def __init__(self, obabel_path="auto", receptor=None, threads=None, **kwargs):
        super(DockingTartarus, self).__init__(
            maximize=False, worst_fitness=10**4)

        # Auto-detect obabel path if not explicitly provided
        self.obabel_path = self._auto_detect_obabel_path(obabel_path)
        self.receptor = receptor
        self.threads = threads

        self.docking_methods = {"4lde": run_docking_4lde,
                                "6y2f": run_docking_6y2f,
                                "1syh": run_docking_1syh}

    def _auto_detect_obabel_path(self, provided_path):
        """
        Cross-platform automatic detection of obabel path

        Args:
            provided_path: User-provided path or "auto" for auto-detection

        Returns:
            str: Valid obabel path or None if not found
        """
        import shutil
        import warnings
        import platform

        # If user provided explicit path, validate it
        if provided_path != "auto" and provided_path:
            if self._test_obabel_path(provided_path):
                print(f"✅ Using provided obabel path: '{provided_path}'")
                return provided_path
            else:
                print(
                    f"⚠️  WARNING: Provided obabel path '{provided_path}' is not valid")
                print(f"🔍 Falling back to auto-detection...")

        print(f"🔍 Auto-detecting obabel path on {platform.system()}...")

        # Strategy 1: Search in system PATH (cross-platform)
        obabel_in_path = shutil.which("obabel")
        if obabel_in_path and self._test_obabel_path(obabel_in_path):
            print(f"✅ Found obabel in system PATH: '{obabel_in_path}'")
            return obabel_in_path

        # Strategy 2: Search common conda environments
        potential_paths = self._get_common_obabel_paths()

        for path in potential_paths:
            if self._test_obabel_path(path):
                print(f"✅ Found obabel at: '{path}'")
                return path

        # Strategy 3: Failed to find obabel
        print(f"❌ ERROR: Could not find a working obabel installation")
        print(
            f"📋 Docking will fail - all molecules will get worst_fitness ({self.worst_fitness})")
        self._print_installation_help()
        warnings.warn(
            "obabel not found - docking evaluations will fail", UserWarning)
        return None

    def _get_common_obabel_paths(self):
        """Get list of common obabel installation paths (cross-platform)"""
        import platform
        from pathlib import Path

        paths = []
        system = platform.system().lower()

        # Get user home directory (cross-platform)
        home = Path.home()

        if system == "linux" or system == "darwin":  # Linux or macOS
            # Common conda/miniconda paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("/opt/miniconda3"),
                Path("/opt/anaconda3"),
                Path("/usr/local/miniconda3"),
                Path("/usr/local/anaconda3")
            ]

            # Common environment names
            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        obabel_path = base / "envs" / env / "bin" / "obabel"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))

                    # Also check base environment
                    base_obabel = base / "bin" / "obabel"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

            # System package manager paths
            system_paths = [
                "/usr/bin/obabel",
                "/usr/local/bin/obabel",
                "/opt/local/bin/obabel"  # MacPorts on macOS
            ]
            paths.extend([p for p in system_paths if Path(p).exists()])

        elif system == "windows":
            # Windows paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("C:/miniconda3"),
                Path("C:/anaconda3"),
                Path("C:/ProgramData/miniconda3"),
                Path("C:/ProgramData/anaconda3")
            ]

            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        # Windows uses Scripts instead of bin
                        obabel_path = base / "envs" / env / "Scripts" / "obabel.exe"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))
                        # Also try Library/bin (some Windows installations)
                        obabel_path2 = base / "envs" / env / "Library" / "bin" / "obabel.exe"
                        if obabel_path2.exists():
                            paths.append(str(obabel_path2))

                    # Base environment
                    base_obabel = base / "Scripts" / "obabel.exe"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

        return paths

    def _test_obabel_path(self, path):
        """Test if obabel path is valid and working"""
        if not path or not os.path.exists(path):
            return False

        if not os.access(path, os.X_OK):
            return False

        # Test if obabel can run (check for library dependencies)
        try:
            result = subprocess.run([path, "--help"],
                                    capture_output=True, timeout=10,
                                    )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError, PermissionError):
            return False

    def _print_installation_help(self):
        """Print platform-specific installation instructions"""
        import platform

        system = platform.system().lower()
        print(f"\n🔧 Installation instructions for {platform.system()}:")

        if system == "linux" or system == "darwin":
            print(f"   conda install -c openbabel openbabel")
            print(f"   # OR")
            if system == "linux":
                print(f"   sudo apt-get install openbabel  # Ubuntu/Debian")
                print(f"   sudo yum install openbabel      # CentOS/RHEL")
            else:  # macOS
                print(f"   brew install open-babel         # Homebrew")
                print(f"   sudo port install openbabel     # MacPorts")

        elif system == "windows":
            print(f"   conda install -c openbabel openbabel")
            print(
                f"   # OR download from: http://openbabel.org/wiki/Category:Installation")

        print(f"🔧 Or specify explicit path in config:")
        print(f'   "obabel_path": "/path/to/your/obabel"')

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        if Chem.MolFromSmiles(candidate):
            return self.calculateDockingScoreTartarus(candidate)
        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for i, mol in enumerate(listMols, start=1):
            if mol:
                mol = Chem.MolToSmiles(mol)
                print(
                    f'\rDocking Molecule {i}/{len(listMols)}', end='', flush=True)
                listScore.append(self.calculateDockingScoreTartarus(mol))
            else:
                listScore.append(self.worst_fitness)

        print()  # Print newline when batch is complete
        return listScore

    def calculateDockingScoreTartarus(self, candidate):
        try:
            output_filename = generate_unique_file_name('lig', 'pdbqt')
            out_location = generate_unique_file_name('pose', 'pdbqt')
            current_script_directory = os.path.dirname(
                os.path.abspath(__file__))
            output_filename = current_script_directory + \
                '/../tartarus/generated_poses/' + output_filename
            out_location = current_script_directory + \
                '/../tartarus/generated_poses/' + out_location
            cmd = [self.obabel_path, "-ismi", "-:" +
                   candidate, "-O", output_filename, "--gen3d"]
            subprocess.run(
                cmd, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            lig_energy = check_energy(output_filename)

            lig_location = output_filename

            score = self.worst_fitness
            # print('energy:', lig_energy)
            if lig_energy < 10000:
                if self.receptor in self.docking_methods:
                    threads = self.threads if self.threads is not None else 1
                    score = self.docking_methods[self.receptor](
                        lig_location, out_location, method='qvina', threads=threads)
                else:
                    print(
                        f"No docking method available for receptor: {self.receptor}")
            else:
                os.system(
                    'rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
                return 10**4

            os.system(
                'rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
            return score

        except Exception as e:
            os.system(
                'rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
            return 10**4

    def method_str(self):
        return "Docking Tartarus"


class DockingTartarusScore(EvaluationFunction):
    """Docking using perform_calc_single logic, compatible with evolutionary pipeline."""

    def __init__(self, obabel_path="auto", receptor="4lde", docking_program="qvina", threads=None):
        super(DockingTartarusScore, self).__init__(
            maximize=False, worst_fitness=10**4)

        # Auto-detect obabel path if not explicitly provided
        self.obabel_path = self._auto_detect_obabel_path(obabel_path)
        self.receptor = receptor
        self.docking_program = docking_program
        self.threads = threads  # threads optional, depends on docking function

    def _auto_detect_obabel_path(self, provided_path):
        """
        Cross-platform automatic detection of obabel path

        Args:
            provided_path: User-provided path or "auto" for auto-detection

        Returns:
            str: Valid obabel path or None if not found
        """
        import shutil
        import warnings
        import platform

        # If user provided explicit path, validate it
        if provided_path != "auto" and provided_path:
            if self._test_obabel_path(provided_path):
                print(f"✅ Using provided obabel path: '{provided_path}'")
                return provided_path
            else:
                print(
                    f"⚠️  WARNING: Provided obabel path '{provided_path}' is not valid")
                print(f"🔍 Falling back to auto-detection...")

        print(f"🔍 Auto-detecting obabel path on {platform.system()}...")

        # Strategy 1: Search in system PATH (cross-platform)
        obabel_in_path = shutil.which("obabel")
        if obabel_in_path and self._test_obabel_path(obabel_in_path):
            print(f"✅ Found obabel in system PATH: '{obabel_in_path}'")
            return obabel_in_path

        # Strategy 2: Search common conda environments
        potential_paths = self._get_common_obabel_paths()

        for path in potential_paths:
            if self._test_obabel_path(path):
                print(f"✅ Found obabel at: '{path}'")
                return path

        # Strategy 3: Failed to find obabel
        print(f"❌ ERROR: Could not find a working obabel installation")
        print(
            f"📋 Docking will fail - all molecules will get worst_fitness ({self.worst_fitness})")
        self._print_installation_help()
        warnings.warn(
            "obabel not found - docking evaluations will fail", UserWarning)
        return None

    def _get_common_obabel_paths(self):
        """Get list of common obabel installation paths (cross-platform)"""
        import platform
        from pathlib import Path

        paths = []
        system = platform.system().lower()

        # Get user home directory (cross-platform)
        home = Path.home()

        if system == "linux" or system == "darwin":  # Linux or macOS
            # Common conda/miniconda paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("/opt/miniconda3"),
                Path("/opt/anaconda3"),
                Path("/usr/local/miniconda3"),
                Path("/usr/local/anaconda3")
            ]

            # Common environment names
            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        obabel_path = base / "envs" / env / "bin" / "obabel"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))

                    # Also check base environment
                    base_obabel = base / "bin" / "obabel"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

            # System package manager paths
            system_paths = [
                "/usr/bin/obabel",
                "/usr/local/bin/obabel",
                "/opt/local/bin/obabel"  # MacPorts on macOS
            ]
            paths.extend([p for p in system_paths if Path(p).exists()])

        elif system == "windows":
            # Windows paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("C:/miniconda3"),
                Path("C:/anaconda3"),
                Path("C:/ProgramData/miniconda3"),
                Path("C:/ProgramData/anaconda3")
            ]

            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        # Windows uses Scripts instead of bin
                        obabel_path = base / "envs" / env / "Scripts" / "obabel.exe"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))
                        # Also try Library/bin (some Windows installations)
                        obabel_path2 = base / "envs" / env / "Library" / "bin" / "obabel.exe"
                        if obabel_path2.exists():
                            paths.append(str(obabel_path2))

                    # Base environment
                    base_obabel = base / "Scripts" / "obabel.exe"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

        return paths

    def _test_obabel_path(self, path):
        """Test if obabel path is valid and working"""
        if not path or not os.path.exists(path):
            return False

        if not os.access(path, os.X_OK):
            return False

        # Test if obabel can run (check for library dependencies)
        try:
            result = subprocess.run([path, "--help"],
                                    capture_output=True, timeout=10,
                                    )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError, PermissionError):
            return False

    def _print_installation_help(self):
        """Print platform-specific installation instructions"""
        import platform

        system = platform.system().lower()
        print(f"\n🔧 Installation instructions for {platform.system()}:")

        if system == "linux" or system == "darwin":
            print(f"   conda install -c openbabel openbabel")
            print(f"   # OR")
            if system == "linux":
                print(f"   sudo apt-get install openbabel  # Ubuntu/Debian")
                print(f"   sudo yum install openbabel      # CentOS/RHEL")
            else:  # macOS
                print(f"   brew install open-babel         # Homebrew")
                print(f"   sudo port install openbabel     # MacPorts")

        elif system == "windows":
            print(f"   conda install -c openbabel openbabel")
            print(
                f"   # OR download from: http://openbabel.org/wiki/Category:Installation")

        print(f"🔧 Or specify explicit path in config:")
        print(f'   "obabel_path": "/path/to/your/obabel"')

    def _get_fitness_single(self, candidate):
        """
        candidate : SMILES string
        """
        if Chem.MolFromSmiles(candidate):
            return self.calculateDockingScore(candidate)
        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        scores = []
        for i, mol in enumerate(listMols, start=1):
            if mol:
                smiles = Chem.MolToSmiles(mol)
                print(f'\rMolecule {i}/{len(listMols)}', end='', flush=True)
                score = self.calculateDockingScore(smiles)
                scores.append(score)
            else:
                scores.append(self.worst_fitness)

        print()  # Print newline when batch is complete
        return scores

    def calculateDockingScore(self, smiles):
        """
        Mimics perform_calc_single logic but encapsulated in a class.
        """
        output_filename = None
        out_location = None
        try:
            passed, status = process_molecule(smiles)
            if status == 'Fail':
                return self.worst_fitness

            output_filename = generate_unique_file_name('lig', 'pdbqt')
            out_location = generate_unique_file_name('pose', 'pdbqt')

            cmd = [self.obabel_path, "-ismi", "-:" +
                   smiles, "-O", output_filename, "--gen3d"]
            subprocess.run(
                cmd, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            lig_energy = check_energy(output_filename)
            if lig_energy >= 10000:
                os.system(
                    f"rm -f {output_filename} {out_location} 2>/dev/null")
                return self.worst_fitness

            threads = self.threads if self.threads is not None else 1
            if self.receptor == "1syh":
                score = run_docking_1syh(
                    output_filename, out_location, method=self.docking_program, threads=threads)
            elif self.receptor == "4lde":
                score = run_docking_4lde(
                    output_filename, out_location, method=self.docking_program, threads=threads)
            elif self.receptor == "6y2f":
                score = run_docking_6y2f(
                    output_filename, out_location, method=self.docking_program, threads=threads)
            else:
                print(f"Unknown receptor: {self.receptor}")
                score = self.worst_fitness

            os.system(f"rm -f {output_filename} {out_location} 2>/dev/null")
            return score

        except Exception as e:
            if output_filename or out_location:
                os.system(f"rm -f {output_filename} {out_location} 2>/dev/null")
            return self.worst_fitness

    def method_str(self):
        return f"Docking Tartarus (perform_calc_single logic) with {self.receptor}"
