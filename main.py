#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code for the (alpha,beta)-SDGB-RBMs classifier appearing in the paper:
D. Petturiti and M. Rifqi (2026).
Credal Ensemble Classification with Structural Discriminative Gaussian-Bernoulli RBMs.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from Bagging_SDGB_RBMs_classifier import Bagging_SDGB_RBMs


# Datasets
datasets = [('datasets/artificial_c_2_standardized.csv', 10, 2),
            ('datasets/artificial_c_3_standardized.csv', 10, 3),
            ('datasets/acoustic_standardized.csv', 50, 4),
            ('datasets/breastcancer_standardized.csv', 30, 2),
            ('datasets/customer_standardized.csv', 7, 2),
            ('datasets/iris_standardized.csv', 4, 3), 
            ('datasets/seeds_standardized.csv', 7, 3),
            ('datasets/student_standardized.csv', 10, 2),
            ('datasets/vertebral_standardized.csv', 6, 3),
            ('datasets/wine_standardized.csv', 13, 3)]


# Extract the characteristic of the dataset
filename, num_visible, num_classes = datasets[1]

# Fix the number of SDGB-RBMs in the ensemble
n_estimators = 10

# Load the dataset
df = pd.read_csv(filename)
x_labels = ['x' + str(i) for i in range(0, num_visible)]
y_labels = ['y' + str(i) for i in range(0, num_classes)]
X_y_oh_df = df[x_labels + y_labels]

print(X_y_oh_df)
y = df[['y']].squeeze()
       

def accuracy(alpha, beta, lr, mult, struct_perc):
    # Stratified 5-fold cross validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Execute the stratified 5-fold cross validation
    accs = []
    num = 0
    denom = 0
    for i, (train_index, test_index) in enumerate(skf.split(X_y_oh_df, y)):
        
        # Extract training and test sets
        # (The dataset is assumed to be in the form of num_visible real variables
        # and num_classes binary columns for the one-hot encoding of the class)
        print(f'Fold {i}:')
        X_train = np.array(X_y_oh_df[x_labels].iloc[train_index])
        X_test = np.array(X_y_oh_df[x_labels].iloc[test_index])
        Y_train = np.array(X_y_oh_df[y_labels].iloc[train_index])
        Y_test = np.array(X_y_oh_df[y_labels].iloc[test_index])
        print('Train set size:', len(X_train))
        print('Test set size:', len(X_test))
        
        
        
        # Create the ensemble classifier
        classifier = Bagging_SDGB_RBMs(n_estimators = n_estimators, 
                              n_visible = num_visible, 
                              n_hidden = mult * (num_visible + num_classes), 
                              n_classes = num_classes,
                              lr = lr, 
                              struct_perc = struct_perc,
                              seed=42,
                              verbose = False)
        
        # Fit the classifier through bagging
        classifier.fit(X_train, Y_train, n_epochs=1000, batch_size=32)
        
        
        # Compute the distributions on the test set for all the modelds
        all_distribs = classifier.ensemble_distributions(X_test)
        
        tot = 0
        for row in range(len(X_test)):
            distribs = [all_distribs[model][row, :] for model in range(n_estimators)]
            
            x_star = X_test[row,:]
            y_star = Y_test[row,:]
            
            distribs = np.array(distribs)
          
            # Compute the reference distribution according to L2 distance (centroid)
            centroid = distribs.sum(axis=0) / distribs.shape[0]
        
            # Compute the L2 distances from the centroid
            distances = np.zeros(distribs.shape[0])
            for i in range(distribs.shape[0]):
                distances[i] = ((distribs[i] - centroid)**2).sum() / distribs.shape[1]
                
            # Compute the beta-quantile of distances
            quantile = np.quantile(distances, beta)
                  
            # Filters the distributions in the credal classifier from outliers
            mask_dist = distances <= quantile
                   
            # Compute the lower and upper envelopes of the filtered credal classifier
            min_dist = distribs[mask_dist].min(axis=0)
            max_dist = distribs[mask_dist].max(axis=0)
                 
            # Compute the alpha-JP mixture of the envelopes
            alpha_mix = alpha * min_dist + (1 - alpha) * max_dist
    
            # Find the optimal class according to the alpha-JP mixture
            i_star = np.argmax(alpha_mix).squeeze()
    
            # Keep track for accuracy
            # (classes are renumbered from 0 to c-1 to coincide with indices)  
            tot += y_star[i_star]
        
        # Compute the accuracy for this fold
        accs.append(tot / len(X_test))
        num += tot
        denom += len(X_test)
        
    
    # Compute the mean and the variance of accuracy in the 5 folds
    accs = np.array(accs)
    print()
    print('*** Result in the 5 folds ***')
    print('Mean accuracy:', np.round(accs.mean() * 100.0, 1), '%')
    print('Std accuracy:', np.round(accs.std() * 100.0, 1), '%')
    return num / denom



for m in [1,2,4,6]:
    print()
    print('*** n_hidden = ', m, '* n_visibile ***')
    acc = accuracy(alpha = 0.5, beta = 0.8, lr = 0.01, mult = m, struct_perc = 0.1)
    print('*** Total accuracy ***')
    print('Total accuracy:', np.round(acc * 100.0, 1), '%')
