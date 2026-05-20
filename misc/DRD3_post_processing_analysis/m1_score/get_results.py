import os
import pandas as pd
from m1wrapper import MoleculeOneWrapper

# Use the same API credentials defined in run_api.py
api_token = 'd3ea682871b04803b423846335e05cc3_c25f16e3f74944d88de4f7cdef1bc265'
API_URL = 'https://retro.app.molecule.one'
output_dir = 'm1_scores_results_perRun'

os.makedirs(output_dir, exist_ok=True)


def get_wrapper():
    """
    Instantiates and returns a MoleculeOneWrapper client
    using the configured API credentials.
    """
    return MoleculeOneWrapper(api_token, API_URL)


def save_results_to_csv(search_id, out_name, sep=';'):
    """
    Retrieves batch search results from MoleculeOne and
    saves them to a CSV file.

    Parameters:
        search_id (str): Identifier returned by the batch submission.
        out_name (str): Output file name.
        sep (str): Field separator for the CSV file.

    Returns:
        str: Full path to the saved CSV file.
    """
    wrapper = get_wrapper()
    search = wrapper.get_batch_search(search_id)

    results = search.get_results()
    results_df = pd.DataFrame(results)

    out_path = os.path.join(output_dir, out_name)
    results_df.to_csv(out_path, index=False, sep=sep)

    return out_path