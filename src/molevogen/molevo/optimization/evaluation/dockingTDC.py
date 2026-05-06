import os
import subprocess
import shutil
from rdkit import Chem


class TDCDockingDRD3:
    def __init__(self, working_dir="benchmark_data", tdc_env_name="bench_tdc-drd3", threads=1):
        self.target = "drd3"
        # Usar caminho absoluto para garantir que o 'conda run' encontra os ficheiros
        self.working_dir = os.path.abspath(working_dir)
        self.tdc_env_name = tdc_env_name
        self.threads = threads

        # Resolve full conda environment path
        conda_env_path = os.path.expanduser(f"~/miniconda3/envs/{tdc_env_name}")
        if not os.path.exists(conda_env_path):
            # Try absolute path if already provided
            conda_env_path = tdc_env_name if os.path.exists(tdc_env_name) else None

        self.conda_env_path = conda_env_path
        self.worst_fitness = 10.0

        if not os.path.exists(self.working_dir):
            os.makedirs(self.working_dir)

        self.receptor_pdbqt = os.path.join(self.working_dir, "drd3.pdbqt")
        self.config_file = os.path.join(self.working_dir, "drd3_config.txt")

        self._prepare_files()

    def _prepare_files(self):
        """Garante o recetor chamando o TDC no ambiente isolado."""
        if not os.path.exists(self.config_file):
            config_content = (
                "center_x = 9.0\ncenter_y = 22.5\ncenter_z = 26.0\n"
                "size_x = 20.0\nsize_y = 20.0\nsize_z = 20.0\nexhaustiveness = 8"
            )
            with open(self.config_file, "w") as f:
                f.write(config_content)

        if not os.path.exists(self.receptor_pdbqt):
            print(f"Preparing receptor file: {self.receptor_pdbqt}")
            tdc_command = (
                "from tdc import Oracle; "
                "try: Oracle(name='drd3_docking', software_class='vina'); "
                "except Exception as e: print(f'TDC Error: {e}')"
            )
            try:
                result = subprocess.run(
                    ["conda", "run", "-n", self.tdc_env_name, "python", "-c", tdc_command],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if result.returncode != 0 and result.stderr:
                    print(f"TDC preparation stderr: {result.stderr}")

                source_paths = [
                    os.path.expanduser("~/tdc_data/drd3_docking/oracle/drd3.pdbqt"),
                    os.path.expanduser("~/tdc_data/drd3_docking/drd3.pdbqt"),
                    "benchmark_data/drd3.pdbqt",
                ]

                for source_path in source_paths:
                    if os.path.exists(source_path):
                        print(f"Found receptor at: {source_path}")
                        shutil.copy(source_path, self.receptor_pdbqt)
                        print(f"Copied to: {self.receptor_pdbqt}")
                        return

                print(f"WARNING: Receptor file not found in any expected location")
                print(f"Expected paths: {source_paths}")
            except subprocess.TimeoutExpired:
                print(f"ERROR: TDC preparation timed out")
            except Exception as e:
                print(f"ERROR: Failed to prepare receptor - {e}")

    def calculate_score(self, smiles_or_mol):
        # 1. Validação básica
        if smiles_or_mol is None:
            return self.worst_fitness
        smiles = (
            smiles_or_mol if isinstance(smiles_or_mol, str) else Chem.MolToSmiles(smiles_or_mol)
        )

        import uuid

        uid = uuid.uuid4().hex
        lig_pdbqt = os.path.join(self.working_dir, f"{uid}.pdbqt")
        out_vina = os.path.join(self.working_dir, f"out_{uid}.pdbqt")

        # 2. Caminhos diretos para os programas (atalho para não usar 'conda run')
        bin_path = "/home/catarinagomes/miniconda3/envs/bench_tdc-drd3/bin"
        obabel = os.path.join(bin_path, "obabel")
        vina = os.path.join(bin_path, "vina")

        try:
            # PASSO A: SMILES -> PDBQT (usando stdin para evitar erros de parênteses)
            subprocess.run(
                [obabel, "-ismi", f"-:{smiles}", "-opdbqt", "-O", lig_pdbqt, "--gen3d"],
                capture_output=True,
                check=True,
            )

            # PASSO B: VINA (exatamente como o teu exemplo simples)
            result = subprocess.run(
                [
                    vina,
                    "--receptor",
                    self.receptor_pdbqt,
                    "--ligand",
                    lig_pdbqt,
                    "--center_x",
                    "9.0",
                    "--center_y",
                    "22.5",
                    "--center_z",
                    "26.0",
                    "--size_x",
                    "20",
                    "--size_y",
                    "20",
                    "--size_z",
                    "20",
                    "--cpu",
                    str(self.threads),
                    "--out",
                    out_vina,
                ],
                capture_output=True,
                text=True,
            )

            # PASSO C: Extrair o número (o score) do texto que o Vina cuspiu
            for line in result.stdout.split("\n"):
                if "REMARK VINA RESULT:" in line or "1 " in line:
                    parts = line.split()
                    # Se for a linha do REMARK é o 4º elemento, se for a tabela é o 2º
                    if "REMARK" in line:
                        return float(parts[3])
                    if len(parts) > 1 and parts[0] == "1":
                        return float(parts[1])

        except Exception as e:
            print(f"Erro na molécula {smiles[:15]}: {e}")
        finally:
            # Limpar ficheiros temporários
            for f in [lig_pdbqt, out_vina]:
                if os.path.exists(f):
                    os.remove(f)

        return self.worst_fitness
