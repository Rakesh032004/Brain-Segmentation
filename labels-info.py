        import numpy as np

        labels = np.load("data/labels_classes_priors/synthseg_segmentation_labels_2.0.npy")
        names = np.load("data/labels_classes_priors/synthseg_segmentation_names_2.0.npy")

        for label, name in zip(labels, names):
            print(f"Label {int(label)}: {name}")
