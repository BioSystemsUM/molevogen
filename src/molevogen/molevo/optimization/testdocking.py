import pandas as pd

import rdkit

x = None

#read smi file in tartarus/tartarus_train_canon.smi, give SMILES name to column
df = pd.read_csv('/home/malves/phd/code/sweetea/sweetea/optimization/tartarus_train_canon.smi', sep='\t', names=['SMILES'])


import subprocess, os
import time
import uuid

from molevogen.molevo.optimization.tartarus.docking import run_docking_6y2f, check_energy, generate_unique_file_name


start_time = time.time()
docking_values = []
for i, smile in enumerate(df['SMILES']):
    try:
        output_filename = generate_unique_file_name('lig', 'pdbqt')
        out_location = generate_unique_file_name('pose', 'pdbqt')
        current_script_directory = os.path.dirname(os.path.abspath(__file__))
        output_filename = current_script_directory + '/' + output_filename
        out_location = current_script_directory + '/' + out_location
        cmd = ["/home/malves/miniconda3/envs/gen_new/bin/obabel", "-ismi","-:" + smile,"-O", output_filename, "--gen3d"]
        subprocess.run(cmd, timeout=20)
        
        
        lig_energy = check_energy(output_filename)
        
        lig_location = output_filename
        
        
        i=0 
        print('energy:', lig_energy)
        if lig_energy < 10000: 
            print('aqui')
            score = run_docking_6y2f(lig_location, out_location, method='qvina')
            print('aqui', score)
        else: 
            i+=1
            score = 10**4
        docking_values.append(score)
        
        os.system('rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
        
    except Exception as e:
        os.system('rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
        score = 10**4
        docking_values.append(score)
        
with open('docking_values.txt', 'w') as f:
    for item in docking_values:
        f.write("%s\n" % item)