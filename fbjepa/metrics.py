"""metrics.py - how well do predicted burned areas match the true (SimFire) ones?"""
import numpy as np
from scipy.stats import spearmanr


def prediction_metrics(pred_cells, true_cells, land):
    """pred_cells, true_cells: burned cells per fire; land: landscape row of each fire.

    MAE        mean absolute error, in cells (1 cell = 50 ft x 50 ft)
    R2         1 = perfect, 0 = no better than always guessing the average
    rank_rho   Spearman rank correlation *inside each landscape*, averaged:
               does the model put that landscape's 8 layouts in the right
               order? This is what the planner needs most.
    """
    pred, true, land = map(np.asarray, (pred_cells, true_cells, land))
    mae = np.abs(pred - true).mean()
    r2 = 1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum()
    rhos = []
    for l in np.unique(land):
        m = land == l
        if m.sum() > 2 and true[m].std() > 0 and pred[m].std() > 0:
            rhos.append(spearmanr(pred[m], true[m])[0])   # [0] = the correlation itself
    return {"MAE_cells": float(mae), "R2": float(r2),
            "rank_rho": float(np.mean(rhos)) if rhos else float("nan")}
