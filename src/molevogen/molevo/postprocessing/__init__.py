"""
molevogen.molevo.postprocessing
================================
Shared postprocessing utilities for molevo EA runs.

Import style (preferred):
    from molevogen.molevo.postprocessing import utils as ppu
    from molevogen.molevo.postprocessing import plots

All public symbols from utils.py are also re-exported here for convenience:
    from molevogen.molevo.postprocessing import load_ea_results, add_composite_score
"""

from .utils import (
    load_postprocessing_config,
    load_results_csv,
    load_multiple_results,
    filter_by_score,
    add_composite_score,
    plot_score_distribution,
    save_filtered_results,
    load_ea_results,
)
from . import plots

__all__ = [
    "load_postprocessing_config",
    "load_results_csv",
    "load_multiple_results",
    "filter_by_score",
    "add_composite_score",
    "plot_score_distribution",
    "save_filtered_results",
    "load_ea_results",
    "plots",
]
