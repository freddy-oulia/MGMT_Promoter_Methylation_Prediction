from pathlib import Path
import numpy as np
import pandas as pd
import torch


class MRIDataset(torch.utils.data.Dataset):
    def __init__(self, root_path, labels, modality):
        self.data = Path(root_path)
        self.labels = labels    # Dataframe

        # Make sure that modalities information are in a list
        if type(modality) == str:
            self.modality = [modality]
        else:
            self.modality = modality

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Read labels file
        row_df = self.labels.iloc[[idx]]
        label = row_df["MGMT_value"].values[0]

        # Image path
        patient_id = row_df['BraTS21ID'].values[0]
        folder_name = str(patient_id).zfill(5)

        data = []
        for modality in self.modality:
            # Read scan
            data_path = self.data / folder_name / modality
            data_path = data_path.with_suffix(".npy")
            data.append(torch.tensor(np.load(data_path), dtype=torch.float32))

        return data, [folder_name, label]
