"""recsys: retrieve-then-rank recommender with a counterfactual A/B simulator.

Modules:
    data              dataset loaders and strict temporal splits
    implicit_feedback explicit->implicit transforms and sessionization
    candidates        popularity / co-occurrence / item2vec / ALS / two-tower
    ranker            feature construction and learned ranker
    coldstart         content fallback and epsilon-exploration with propensities
    simulator         feedback simulator (arrivals, position bias, choice model)
    counterfactual    IPS / SNIPS / replay estimators and power analysis
    bias              exposure Gini, diversity, popularity-mass, cohorts
    api               FastAPI serving with propensity logging
"""

__version__ = "0.1.0"
