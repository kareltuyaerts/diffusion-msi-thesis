import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import time 
import os
from joblib import parallel_backend

def load_split_data(real_data_dir='data/splits', synthetic_data_dir='data/generated_data', balance_synth=True, shuffle=True, seed=42):
    # load real train/test splits 
    X_train_real = np.load(f'{real_data_dir}/X_train_real.npy')
    y_train_real = np.load(f'{real_data_dir}/y_train_real.npy')
    X_test_real = np.load(f'{real_data_dir}/X_test.npy')
    y_test_real = np.load(f'{real_data_dir}/y_test.npy')
    
    print(f"Loaded real training data: {X_train_real.shape}, labels: {y_train_real.shape}")
    print(f"Loaded real test data: {X_test_real.shape}, labels: {y_test_real.shape}")
    
    # load generated data
    X_synth = np.load(f'{synthetic_data_dir}/X_synthetic_guided.npy')
    y_synth = np.load(f'{synthetic_data_dir}/y_synthetic_guided.npy')
    print("Loaded synthetic data: ", X_synth.shape, y_synth.shape)
    X_synth = X_synth.reshape((X_synth.shape[0], -1))

    if balance_synth:
        np.random.seed(seed)
        n_real = X_train_real.shape[0]
        indices = np.random.choice(X_synth.shape[0], size=n_real, replace=False)
        X_synth = X_synth[indices]
        y_synth = y_synth[indices]
        print(f"Balanced synthetic data to match real data: {X_synth.shape}")

    np.random.seed(seed)
    perm = np.random.permutation(X_train_real.shape[0])
    X_train_real = X_train_real[perm]
    y_train_real = y_train_real[perm]

    perm = np.random.permutation(X_synth.shape[0])
    X_synth = X_synth[perm]
    y_synth = y_synth[perm]

    X_train_combined = np.concatenate([X_train_real, X_synth], axis=0)
    y_train_combined = np.concatenate([y_train_real, y_synth], axis=0)

    if shuffle:
        np.random.seed(seed)
        perm = np.random.permutation(X_train_combined.shape[0])
        X_train_combined = X_train_combined[perm]
        y_train_combined = y_train_combined[perm]
        print("Shuffled combined training data")

    return X_train_combined, y_train_combined, X_test_real, y_test_real

def get_slurm_cores():
    try:
        cpus_per_node = os.environ.get('SLURM_JOB_CPUS_PER_NODE', '')
        if '(' in cpus_per_node:
            cores_part = cpus_per_node.split('(')[0]
            num_nodes = int(cpus_per_node.split('x')[1].strip(')'))
            return int(cores_part) * num_nodes
        elif cpus_per_node:
            return int(cpus_per_node)
    except (ValueError, IndexError):
        pass
    return 4

def train_and_evaluate_svm_with_synthetic(sample_fraction=1.0):
    start_time = time.time()
    seed = 4

    X_train, y_train, X_test, y_test = load_split_data(balance_synth=False, shuffle=True, seed=seed)

    if sample_fraction < 1.0:
        sample_size = int(len(X_train) * sample_fraction)
        indices = np.random.choice(len(X_train), sample_size, replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]
        print(f"Subsampled training data to {sample_fraction:.1%}: {X_train.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    param_grid_linear = {'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
    param_grid_rbf = {'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000], 'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10, 100]}

    n_jobs = get_slurm_cores()
    print(f"Using {n_jobs} cores for parallel processing")

    print("Training Linear SVM...")
    with parallel_backend('loky'):
        svm_linear = GridSearchCV(SVC(kernel='linear', probability=False, cache_size=2000),
                                  param_grid_linear, cv=5, scoring='accuracy', n_jobs=n_jobs, verbose=0)
        svm_linear.fit(X_train_scaled, y_train)
    print(f"Best linear SVM params: {svm_linear.best_params_}")

    print("Training RBF SVM...")
    with parallel_backend('loky'):
        svm_rbf = GridSearchCV(SVC(kernel='rbf', probability=False, cache_size=2000),
                               param_grid_rbf, cv=5, scoring='accuracy', n_jobs=n_jobs, verbose=0)
        svm_rbf.fit(X_train_scaled, y_train)
    print(f"Best RBF SVM params: {svm_rbf.best_params_}")

    # predictions
    y_pred_linear = svm_linear.best_estimator_.predict(X_test_scaled)
    y_pred_rbf = svm_rbf.best_estimator_.predict(X_test_scaled)

    # decision scores for AUC
    y_scores_linear = svm_linear.best_estimator_.decision_function(X_test_scaled)
    y_scores_rbf = svm_rbf.best_estimator_.decision_function(X_test_scaled)

    # compute metrics
    linear_accuracy = accuracy_score(y_test, y_pred_linear)
    linear_f1 = f1_score(y_test, y_pred_linear)
    linear_auc = roc_auc_score(y_test, y_scores_linear)

    rbf_accuracy = accuracy_score(y_test, y_pred_rbf)
    rbf_f1 = f1_score(y_test, y_pred_rbf)
    rbf_auc = roc_auc_score(y_test, y_scores_rbf)

    # print results
    print("\nLinear SVM Results:")
    print(classification_report(y_test, y_pred_linear))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_linear))

    print("\nRBF SVM Results:")
    print(classification_report(y_test, y_pred_rbf))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_rbf))

    total_time = time.time() - start_time

    print("\n========== EXPERIMENT SUMMARY ==========")
    print(f"Training data size: {X_train.shape}")
    print(f"Test data size: {X_test.shape}")
    print(f"Linear SVM: Accuracy = {linear_accuracy:.2%}, F1 = {linear_f1:.2%}, AUC = {linear_auc:.2%}, C = {svm_linear.best_params_['C']}")
    print(f"RBF SVM: Accuracy = {rbf_accuracy:.2%}, F1 = {rbf_f1:.2%}, AUC = {rbf_auc:.2%}, C = {svm_rbf.best_params_['C']}, gamma = {svm_rbf.best_params_['gamma']}")
    print(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print("=========================================")

if __name__ == "__main__":
    train_and_evaluate_svm_with_synthetic(sample_fraction=1.0)
