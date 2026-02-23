#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code for the (alpha,beta)-SDGB-RBMs classifier appearing in the paper:
D. Petturiti and M. Rifqi (2026).
Credal Ensemble Classification with Structural Discriminative Gaussian-Bernoulli RBMs.
"""

import numpy as np

class SDGB_RBM:
    def __init__(self, n_visible, n_hidden, n_classes, lr=1e-3, struct_perc=0.15, seed=None, verbose=False):

        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.lr = lr
        self.struct_perc = struct_perc
        self.verbose = verbose
        self.seed = seed
        
        self.rng = np.random.default_rng(self.seed)
        
        # Masks
        self.E = self.rng.binomial(size=(n_hidden, n_visible), n = 1, p = 1 - self.struct_perc)
        self.F = self.rng.binomial(size=(n_hidden, n_classes), n = 1, p = 1 - self.struct_perc)

        # Weights
        self.W = 0.01 * self.rng.standard_normal((n_hidden, n_visible))
        self.U = 0.01 * self.rng.standard_normal((n_hidden, n_classes))

        # Masked weights
        self.W = self.W * self.E
        self.U = self.U * self.F

        # Bias
        self.c = np.zeros(n_hidden)
        self.d = np.zeros(n_classes)

    def _sigmoid(self, x):
        return 1. / (1. + np.exp(-x))

    def _softmax(self, x):
        x = x - np.max(x, axis=1, keepdims=True)
        e = np.exp(x)
        return e / np.sum(e, axis=1, keepdims=True)

    def p_h_given_x_y(self, x, y):
        return self._sigmoid(x @ self.W.T + y @ self.U.T + self.c)

    def p_y_given_x(self, x):
        h = self._sigmoid(x @ self.W.T + self.c)
        return self._softmax(h @ self.U + self.d)

    def fit(self, X, Y, n_epochs=50, batch_size=32):
        N = X.shape[0]

        for epoch in range(n_epochs):
            perm = self.rng.permutation(N)

            for i in range(0, N, batch_size):
                x = X[perm[i:i+batch_size]]
                y = Y[perm[i:i+batch_size]]

                # Positive phase
                h_pos = self.p_h_given_x_y(x, y)
                h_s = (self.rng.random(h_pos.shape) < h_pos).astype(float)

                # Negative phase (labels only)
                y_neg = self._softmax(h_s @ self.U + self.d)
                h_neg = self.p_h_given_x_y(x, y_neg)

                lr = self.lr #/ x.shape[0]

                self.W += lr * (h_pos.T @ x - h_neg.T @ x) * self.E
                self.U += lr * (h_pos.T @ y - h_neg.T @ y_neg) * self.F
                self.c += lr * np.sum(h_pos - h_neg, axis=0)
                self.d += lr * np.sum(y - y_neg, axis=0)

                # Masked weights
                self.W = self.W * self.E
                self.U = self.U * self.F
               
            # Print the accuracy
            if self.verbose == True and epoch % 10 == 0:
                acc = np.mean(self.predict(X) == np.argmax(Y, axis=1))
                print(f"Epoch {epoch}, accuracy={acc:.3f}")

    