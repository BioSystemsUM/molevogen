from rdkit import Chem
import os
import signal
import pandas as pd

class Timeout():
  """Timeout class using ALARM signal"""
  class Timeout(Exception): pass

  def __init__(self, sec):
    self.sec = sec

  def __enter__(self):
    signal.signal(signal.SIGALRM, self.raise_timeout)
    signal.alarm(self.sec)

  def __exit__(self, *args):
    signal.alarm(0) # disable alarm

  def raise_timeout(self, *args):
    raise Timeout.Timeout()

def smi_to_mols(file_path):
  mols = []
  with open(file_path, 'r') as file:
    for line in file.readlines():
      mols.append(Chem.MolFromSmiles(line.strip('\n')))
  return mols

def get_score_from_file(file_path):
  score = 'NaN'
  with open(file_path, 'r') as f:
      lines = f.readlines()
      for i, line in enumerate(lines):
          if line.startswith('> <minimizedAffinity>'):
              score = lines[i+1].strip('\n')
              break
  return score
    
def run_gnina(mol, worst_fitness=0.0):
    ROOT_DIR = os.path.dirname(__file__) + '/'
    try:
      with Timeout(900):
          Chem.rdmolfiles.SDWriter('{0}mol.sdf'.format(ROOT_DIR)).write(mol)
          os.system('gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r2_front.txt -o {0}front.sdf --cnn_scoring none'.format(ROOT_DIR))
          os.system('gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r3_inside.txt -o {0}inside.sdf --cnn_scoring none'.format(ROOT_DIR))
          os.system('gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r2_back.txt -o {0}back.sdf --cnn_scoring none'.format(ROOT_DIR))
          f_score = get_score_from_file('{0}front.sdf'.format(ROOT_DIR))
          i_score = get_score_from_file('{0}inside.sdf'.format(ROOT_DIR))
          b_score = get_score_from_file('{0}back.sdf'.format(ROOT_DIR))
          result = [float(f_score), float(i_score), float(b_score)] 
          
          return min(result)

    except Timeout.Timeout:
      return worst_fitness


if __name__ == '__main__':
  smiles = []
  scores = []
  mols = smi_to_mols('smiles_allSweet.smi')
  for i, mol in enumerate(mols):
    if i < 2:
      print(Chem.MolToSmiles(mol))
      smiles.append(Chem.MolToSmiles(mol))
      scores.append(run_gnina(mol))
  
  df = pd.DataFrame(data={'smiles':smiles,'score':scores})
  df.to_csv('result_gnina.csv')

