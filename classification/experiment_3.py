import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import time
import os
from joblib import parallel_backend

def load_split_data(real_data_dir='data/splits', synthetic_data_dir='data/generated_data', shuffle=True, seed=42):
    X_train_real = np.load(f'{real_data_dir}/X_train_real.npy')
    y_train_real = np.load(f'{real_data_dir}/y_train_real.npy')
    X_test_real = np.load(f'{real_data_dir}/X_test.npy')
    y_test_real = np.load(f'{real_data_dir}/y_test.npy')

    X_synth = np.load(f'{synthetic_data_dir}/X_synthetic_guided.npy')
    y_synth = np.load(f'{synthetic_data_dir}/y_synthetic_guided.npy')
    X_synth = X_synth.reshape((X_synth.shape[0], -1))

    if shuffle:
        np.random.seed(seed)
        perm = np.random.permutation(X_train_real.shape[0])
        X_train_real = X_train_real[perm]
        y_train_real = y_train_real[perm]

        perm = np.random.permutation(X_synth.shape[0])
        X_synth = X_synth[perm]
        y_synth = y_synth[perm]

    return X_train_real, y_train_real, X_synth, y_synth, X_test_real, y_test_real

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

def run_svm_experiment(X_train, y_train, X_test, y_test, n_jobs):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    param_grid_linear = {'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
    param_grid_rbf = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10, 100]
    }

    with parallel_backend('loky'):
        # svm_linear = GridSearchCV(SVC(kernel='linear', cache_size=2000, probability=True), param_grid_linear, cv=5, scoring='accuracy', n_jobs=n_jobs, verbose=0)
        svm_linear = GridSearchCV(SVC(kernel='linear', cache_size=2000), param_grid_linear, cv=5, scoring='accuracy', n_jobs=n_jobs, verbose=0)
        svm_linear.fit(X_train_scaled, y_train)

        # svm_rbf = GridSearchCV(SVC(kernel='rbf', cache_size=2000, probability=True), param_grid_rbf, cv=5, scoring='accuracy', n_jobs=n_jobs, verbose=0)
        svm_rbf = GridSearchCV(SVC(kernel='rbf', cache_size=2000), param_grid_rbf, cv=5, scoring='accuracy', n_jobs=n_jobs, verbose=0)
        svm_rbf.fit(X_train_scaled, y_train)

    y_pred_linear = svm_linear.best_estimator_.predict(X_test_scaled)
    # y_proba_linear = svm_linear.best_estimator_.predict_proba(X_test_scaled)[:, 1]
    y_scores_linear = svm_linear.best_estimator_.decision_function(X_test_scaled)

    y_pred_rbf = svm_rbf.best_estimator_.predict(X_test_scaled)
    # y_proba_rbf = svm_rbf.best_estimator_.predict_proba(X_test_scaled)[:, 1]
    y_scores_rbf = svm_rbf.best_estimator_.decision_function(X_test_scaled)

    linear_acc = accuracy_score(y_test, y_pred_linear)
    linear_f1 = f1_score(y_test, y_pred_linear)
    # linear_auc = roc_auc_score(y_test, y_proba_linear)
    linear_auc = roc_auc_score(y_test, y_scores_linear)

    rbf_acc = accuracy_score(y_test, y_pred_rbf)
    rbf_f1 = f1_score(y_test, y_pred_rbf)
    # rbf_auc = roc_auc_score(y_test, y_proba_rbf)
    rbf_auc = roc_auc_score(y_test, y_scores_rbf)

    return {
        'linear': {'accuracy': linear_acc, 'f1': linear_f1, 'auc': linear_auc},
        'rbf': {'accuracy': rbf_acc, 'f1': rbf_f1, 'auc': rbf_auc}
    }

def balanced_sample_per_class(X, y, n_per_class, seed=None):
    np.random.seed(seed)
    classes = np.unique(y)
    indices = []

    for c in classes:
        c_indices = np.where(y == c)[0]
        chosen = np.random.choice(c_indices, n_per_class, replace=False)
        indices.append(chosen)

    indices = np.concatenate(indices)
    np.random.shuffle(indices)
    return X[indices], y[indices]

def run_experiments_across_sizes(runs_per_size=40):
    n_jobs = get_slurm_cores()
    X_train_real, y_train_real, X_synth, y_synth, X_test, y_test = load_split_data()

    sizes = [16, 32, 64, 128]
    metrics_list = ['accuracy', 'f1', 'auc']
    results_with_synth = {
        size: {f'{model}_{metric}': [] for model in ['linear', 'rbf'] for metric in metrics_list}
        for size in sizes
    }
    results_no_synth = {
        size: {f'{model}_{metric}': [] for model in ['linear', 'rbf'] for metric in metrics_list}
        for size in sizes
    }

    for size in sizes:
        n_real_per_class = size // 2
        n_synth_per_class = n_real_per_class * 10

        print(f"\n=== Running experiments WITH synthetic data: {size} real + {n_synth_per_class * 2} synthetic ===")
        for run in range(runs_per_size):
            np.random.seed(run)

            X_real_subset, y_real_subset = balanced_sample_per_class(X_train_real, y_train_real, n_real_per_class, seed=run)
            X_synth_subset, y_synth_subset = balanced_sample_per_class(X_synth, y_synth, n_synth_per_class, seed=run)

            X_train_combined = np.concatenate([X_real_subset, X_synth_subset], axis=0)
            y_train_combined = np.concatenate([y_real_subset, y_synth_subset], axis=0)

            perm = np.random.permutation(len(X_train_combined))
            X_train_combined = X_train_combined[perm]
            y_train_combined = y_train_combined[perm]

            metrics = run_svm_experiment(X_train_combined, y_train_combined, X_test, y_test, n_jobs)

            for model in ['linear', 'rbf']:
                for metric in metrics_list:
                    results_with_synth[size][f'{model}_{metric}'].append(metrics[model][metric])

            print(f"Run {run + 1}/{runs_per_size} done (WITH synthetic): Linear acc={metrics['linear']['accuracy']:.2%}, RBF acc={metrics['rbf']['accuracy']:.2%}")

        print(f"\n=== Running experiments WITHOUT synthetic data: {size} real only ===")
        for run in range(runs_per_size):
            np.random.seed(run)

            X_real_subset, y_real_subset = balanced_sample_per_class(X_train_real, y_train_real, n_real_per_class, seed=run)

            metrics = run_svm_experiment(X_real_subset, y_real_subset, X_test, y_test, n_jobs)

            for model in ['linear', 'rbf']:
                for metric in metrics_list:
                    results_no_synth[size][f'{model}_{metric}'].append(metrics[model][metric])

            print(f"Run {run + 1}/{runs_per_size} done (WITHOUT synthetic): Linear acc={metrics['linear']['accuracy']:.2%}, RBF acc={metrics['rbf']['accuracy']:.2%}")

    print("\n===== SUMMARY OF RESULTS (WITH SYNTHETIC DATA) =====")
    for size in sizes:
        print(f"\nTraining size: {size} real + {size//2 * 10 * 2} synthetic")
        for model in ['linear', 'rbf']:
            for metric in metrics_list:
                vals = results_with_synth[size][f'{model}_{metric}']
                print(f"{model.upper()} SVM - {metric.upper()}: {np.mean(vals):.2%} ± {np.std(vals):.2%}")

    print("\n===== SUMMARY OF RESULTS (WITHOUT SYNTHETIC DATA) =====")
    for size in sizes:
        print(f"\nTraining size: {size} real only")
        for model in ['linear', 'rbf']:
            for metric in metrics_list:
                vals = results_no_synth[size][f'{model}_{metric}']
                print(f"{model.upper()} SVM - {metric.upper()}: {np.mean(vals):.2%} ± {np.std(vals):.2%}")

if __name__ == "__main__":
    start_time = time.time()
    run_experiments_across_sizes(runs_per_size=20)
    total_time = time.time() - start_time
    print(f"\nTotal execution time: {total_time / 60:.2f} minutes")
