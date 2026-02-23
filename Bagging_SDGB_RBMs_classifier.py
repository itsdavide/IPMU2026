#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code for the (alpha,beta)-SDGB-RBMs classifier appearing in the paper:
D. Petturiti and M. Rifqi (2026).
Credal Ensemble Classification with Structural Discriminative Gaussian-Bernoulli RBMs.
"""

import numpy as np

from SDGB_RBM_classifier import SDGB_RBM

class Bagging_SDGB_RBMs:
    def __init__(self, n_estimators,
                 n_visible, n_hidden, n_classes,
                 lr=1e-3, struct_perc=0.1, seed=None, verbose=True):

        self.models = []
        self.oob_indices = []  # To keep track of OOB samples
        self.n_estimators = n_estimators
        self.struct_perc = struct_perc
        self.seed = seed
        self.verbose = verbose
        
        self.rng = np.random.default_rng(self.seed)

        for i in range(n_estimators):
            self.models.append(
                SDGB_RBM(
                    n_visible=n_visible,
                    n_hidden=n_hidden,
                    n_classes=n_classes,
                    lr=lr,
                    seed=i,
                    struct_perc=struct_perc
                )
            )

    def fit(self, X, Y, n_epochs=50, batch_size=32):
        N = X.shape[0]

        self.oob_indices = []

        for i, model in enumerate(self.models):
            # Bootstrap sampling
            idx = self.rng.choice(N, N, replace=True)
            Xb = X[idx]
            Yb = Y[idx]

            # OOB samples
            oob_idx = np.setdiff1d(np.arange(N), np.unique(idx))
            self.oob_indices.append(oob_idx)

            if self.verbose == True:
                print(f"Training model {i+1}/{self.n_estimators}, OOB samples: {len(oob_idx)}")
            
            model.fit(Xb, Yb, n_epochs, batch_size)
            
            
    def ensemble_distributions(self, x_star):
        distributions = []
        for model in self.models:
            distributions.append(model.p_y_given_x(x_star))
        return np.array(distributions)
