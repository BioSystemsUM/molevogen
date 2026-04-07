"""
figures package — re-exports all public symbols from submodules for backward compatibility.

Callers using:
    from molevogen.deepmolgen import figures
    figures.plotTraining(...)

or:
    from molevogen.deepmolgen.figures import plot_umap_scatter

continue to work without any changes.
"""
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('default')
sns.set_palette("colorblind")

from .training import (  # noqa: E402
    plotTraining,
    plotTrainVsVal,
    plotTraining_comparison,
    plotSmoothness,
    plotFineTune,
    plot_training_curves_enhanced,
)

from .generation import (  # noqa: E402
    plot_generation_quality_metrics,
    plot_generation_quality_evolution,
    plot_latent_space_analysis,
    plot_temperature_sweep,
)

from .chemical_space import (  # noqa: E402
    create_chemical_space_tsne,
    calculate_chemical_space_overlap,
    plot_umap_scatter,
    plot_tsne_scatter,
)

from .properties import (  # noqa: E402
    plot_molecular_properties_evolution,
    create_molecular_properties_summary_table,
    plot_dual_molecular_properties,
    plot_dual_property_distributions,
    plot_raincloud_molecular_distributions,
    plot_multi_epoch_raincloud_distributions,
)

from .similarity import (  # noqa: E402
    tanimotoSimilarity,
    plotDistributions,
    plotSimilarities,
)

from .biological import (  # noqa: E402
    plot_mtb_activity_evolution,
    plot_mtb_activity_distribution,
    plot_h37rv_evolution,
    plot_h37rv_mic_distribution,
    plot_sweetness_evolution,
    plot_generic_metric_evolution,
    BIOLOGICAL_METRIC_PLOTS,
)

from .utils import (  # noqa: E402
    file2mols,
    DrawMolsZoomed,
)

__all__ = [
    # training
    "plotTraining",
    "plotTrainVsVal",
    "plotTraining_comparison",
    "plotSmoothness",
    "plotFineTune",
    "plot_training_curves_enhanced",
    # generation
    "plot_generation_quality_metrics",
    "plot_generation_quality_evolution",
    "plot_latent_space_analysis",
    # chemical_space
    "create_chemical_space_tsne",
    "calculate_chemical_space_overlap",
    "plot_umap_scatter",
    "plot_tsne_scatter",
    # properties
    "plot_molecular_properties_evolution",
    "create_molecular_properties_summary_table",
    "plot_dual_molecular_properties",
    "plot_dual_property_distributions",
    "plot_raincloud_molecular_distributions",
    "plot_multi_epoch_raincloud_distributions",
    # similarity
    "tanimotoSimilarity",
    "plotDistributions",
    "plotSimilarities",
    # biological
    "plot_mtb_activity_evolution",
    "plot_mtb_activity_distribution",
    "plot_h37rv_evolution",
    "plot_h37rv_mic_distribution",
    "plot_sweetness_evolution",
    "plot_generic_metric_evolution",
    "BIOLOGICAL_METRIC_PLOTS",
    # utils
    "file2mols",
    "DrawMolsZoomed",
]
