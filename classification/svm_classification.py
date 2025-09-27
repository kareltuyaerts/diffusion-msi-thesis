import numpy as np
import matplotlib.pyplot as plt
import os
import gc
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from classification.patch_utils import patch_extraction_per_dataset, reconstruct_spatial_maps

def load_balanced_data(base_dir='data/preprocessed_output/cohort_output', max_samples_per_class=1000):
    dataset_names = ['DMSI0002_F885naive_LipidNeg_IMZML-001',
                     'DMSI0004_F983CPH_LipidNeg_IMZML-002',
                     'DMSI0005_F894CPH_LipidNeg_IMZML-008',
                     'DMSI0006_FF886naive_LipidNeg_IMZML-005',
                     'DMSI0008_F895CPH_LipidNeg_IMZML-004',
                     'DMSI0009_F887Naive_LipidNeg_IMZML-006',
                     'DMSI0011_F896CPH_LipidNegIMZML-007',
                     'DMSI0012_F888Naive_LipidNeg_IMZML-003'
                    ]
    
    # load data
    nmf_matrix = np.load(os.path.join(base_dir, 'stacked_nmf_matrix.npy'))
    row2grid = np.load(os.path.join(base_dir, 'stacked_row2grid.npy'))
    
    # extract patches
    X, y = patch_extraction_per_dataset(nmf_matrix, row2grid, dataset_names)
    
    # separate classes
    class_0_indices = np.where(y == 0)[0]
    class_1_indices = np.where(y == 1)[0]
    
    n_class_0 = len(class_0_indices)
    n_class_1 = len(class_1_indices)
    
    print(f"Original dataset: Class 0: {n_class_0} samples, Class 1: {n_class_1} samples")
    
    np.random.seed(42)
    
    np.random.shuffle(class_0_indices)
    np.random.shuffle(class_1_indices)
    
    samples_per_class = min(n_class_0, n_class_1, max_samples_per_class)
    
    # equal number of samples per class
    balanced_0_indices = class_0_indices[:samples_per_class]
    balanced_1_indices = class_1_indices[:samples_per_class]
    
    # balanced dataset
    balanced_indices = np.concatenate([balanced_0_indices, balanced_1_indices])
    X_balanced = X[balanced_indices]
    y_balanced = y[balanced_indices]
    
    # shuffle 
    shuffle_indices = np.arange(len(y_balanced))
    np.random.shuffle(shuffle_indices)
    X_balanced = X_balanced[shuffle_indices]
    y_balanced = y_balanced[shuffle_indices]
    
    # partition into training and testing sets
    train_size = int(len(y_balanced) * 0.8)
    
    X_train = X_balanced[:train_size]
    y_train = y_balanced[:train_size]
    X_test = X_balanced[train_size:]
    y_test = y_balanced[train_size:]
    
    def class_distribution(labels):
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))
    
    print("Class distribution:")
    print(f" Full balanced dataset: {class_distribution(y_balanced)}")
    print(f" Training set: {class_distribution(y_train)}")
    print(f" Test set: {class_distribution(y_test)}")
    print(f" Number of samples used: {len(y_balanced)} out of {len(y)}")
    print(f" Number of samples per class: {samples_per_class}")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate_svm():
    X_train, X_test, y_train, y_test = load_balanced_data(max_samples_per_class=1000)
    
    # standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # expanded hyperparameter grids
    param_grid_linear = {'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
    param_grid_rbf = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10, 100]
    }

    # grid search + 5 fold cross validation
    svm_linear = GridSearchCV(SVC(kernel='linear'), param_grid_linear, cv=5, scoring='accuracy')
    svm_rbf = GridSearchCV(SVC(kernel='rbf'), param_grid_rbf, cv=5, scoring='accuracy')

    # train with linear and RBF kernel
    print("Training Linear SVM...")
    svm_linear.fit(X_train_scaled, y_train)
    
    print("Training RBF SVM...")
    svm_rbf.fit(X_train_scaled, y_train)

    # best parameters
    print(f"Best Linear SVM parameters: {svm_linear.best_params_}")
    print(f"Best RBF SVM parameters: {svm_rbf.best_params_}")
    
    # predict class labels
    y_pred_linear = svm_linear.best_estimator_.predict(X_test_scaled)
    y_pred_rbf = svm_rbf.best_estimator_.predict(X_test_scaled)
    
    # decision function (for AUC)
    y_scores_linear = svm_linear.best_estimator_.decision_function(X_test_scaled)
    y_scores_rbf = svm_rbf.best_estimator_.decision_function(X_test_scaled)
    
    # metrics
    print("\nLinear SVM Results:")
    print(classification_report(y_test, y_pred_linear))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_linear))
    
    print("\nRBF SVM Results:")
    print(classification_report(y_test, y_pred_rbf))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_rbf))
    
    acc_linear = accuracy_score(y_test, y_pred_linear)
    acc_rbf = accuracy_score(y_test, y_pred_rbf)
    f1_linear = f1_score(y_test, y_pred_linear)
    f1_rbf = f1_score(y_test, y_pred_rbf)
    auc_linear = roc_auc_score(y_test, y_scores_linear)
    auc_rbf = roc_auc_score(y_test, y_scores_rbf)
    
    print(f"Linear SVM - Accuracy: {acc_linear:.2%}, F1 Score: {f1_linear:.2%}, AUC: {auc_linear:.2%}")
    print(f"RBF SVM - Accuracy: {acc_rbf:.2%}, F1 Score: {f1_rbf:.2%}, AUC: {auc_rbf:.2%}")

if __name__ == "__main__":
    train_and_evaluate_svm()