# import numpy as np
# import os
# import glob
# from sklearn.model_selection import train_test_split

# def load_data():
#     # load flattened patches
#     X = []
#     y = []

#     base_dir = "data/preprocessed_output/"

#     # iterate over dataset directories
#     for dataset_path in sorted(glob.glob(os.path.join(base_dir, "*"))):
#         dataset_name = os.path.basename(dataset_path)  
#         label = 1 if "CPH" in dataset_name else 0  # assign label based on name

#         patch_files = sorted(glob.glob(os.path.join(dataset_path, "patches", "*.npy")))
        
#         for patch_file in patch_files:
#             patch = np.load(patch_file)  # flattened patch
#             X.append(patch)
#             y.append(label)

#     # convert to npy 
#     X = np.array(X)
#     y = np.array(y)

#     # save
#     np.save("classification/input/patches.npy", X)
#     np.save("classification/input/labels.npy", y)

#     print(f"Saved patches.npy ({X.shape}) and labels.npy ({y.shape})")

#     # split data
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

#     # check class distribution
#     def class_distribution(y):
#         unique, counts = np.unique(y, return_counts=True)
#         return dict(zip(unique, counts))

#     print("Class distribution:")
#     print(f"  Full dataset: {class_distribution(y)}")
#     print(f"  Training set: {class_distribution(y_train)}")
#     print(f"  Test set: {class_distribution(y_test)}")

#     return X_train, X_test, y_train, y_test
