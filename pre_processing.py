# imports
from pathlib import Path
import os
import warnings
import shutil
import numpy as np
import pandas as pd
import SimpleITK as sitk
import cv2

# Paths
RAW_DATASET_PATH = Path("Dataset/raw_train")
SAVE_CONVERTED_PATH = Path("Dataset/Converted")

MODALITIES = ["FLAIR", "T1w", "T1wCE", "T2w"]


def remove_0_padding(data):
    """
    This function will remove 0-padding on the 3rd dimension and return a flag if this dimension is empty
    :param data: Scan in a numpy array
    :return: The scan without 0-padding and a boolean (True) if there are no more slices in the 3rd dimension
    """
    empty = False
    # We remove 0-padding in every dimension
    for dimension in range(3):
        mask = np.ones(data.shape[dimension], dtype=bool)
        for i in range(data.shape[dimension]):
            if dimension == 0:
                if np.all((data[i, :, :] == 0)):
                    mask[i] = False
            elif dimension == 1:
                if np.all((data[:, i, :] == 0)):
                    mask[i] = False
            else:
                if np.all((data[:, :, i] == 0)):
                    mask[i] = False

        if dimension == 0:
            data = data[mask, :, :]
        elif dimension == 1:
            data = data[:, mask, :]
        else:
            data = data[:, :, mask]

        # If we got rid of every slices
        if data.shape[dimension] == 0:
            empty = True

    return data, empty


def converting_scans(path, reorientation='LAS'):
    """
    This function will convert the dicom files into .npy files for every patient and modality
    :param path: Path to the raw dataset
    :param reorientation: String to reorient the scan
        - right to Left
        - posterior to Anterior
        - inferior to Superior
    :return: The converted files are in the Converted/ folder
    """
    print("Start converting .dcm files into .npy")
    for patient_id in [i for i in os.listdir(path) if not i.startswith(".")]:
        flag = False
        save_path = SAVE_CONVERTED_PATH / patient_id
        save_path.mkdir(parents=True, exist_ok=True)

        # For each patient: read dicom files and extract numpy array
        for modality in MODALITIES:
            files_path = path/patient_id/modality

            try:
                series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(files_path))
                series_file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(files_path), series_ids[0])
                series_reader = sitk.ImageSeriesReader()
                series_reader.SetFileNames(series_file_names)

                image_data = series_reader.Execute()  # Load the image
                reoriented = sitk.DICOMOrient(image_data, reorientation)  # Reorient the image
            except Exception as e:
                # Unable to convert from dicom to nifti
                message = f"Unable to convert patient: {patient_id} at modality: {modality}"
                warnings.warn(message)
                print(e)
            else:
                # Extract array from image
                scan = sitk.GetArrayFromImage(reoriented)
                scan, flag = remove_0_padding(scan)

                if not flag:
                    # There is still content, so we save the scan
                    namefile = modality
                    np.save(str(save_path / namefile), scan)
                else:
                    # There is no more slices in one of the three dimensions
                    break

        # Patient must be removed from the dataset since there are no images in at least one modality
        if flag:
            # Remove the whole patient in the dataset (image files)
            shutil.rmtree(save_path)

            # Remove the patient in the label file
            label_path = "train_labels.csv"
            labels = pd.read_csv(label_path)
            row_to_del = labels.loc[labels['BraTS21ID'] == int(patient_id)]
            labels.drop(list(row_to_del.index.values), inplace=True)
            labels = labels.iloc[:, 0:2]  # The first column is the index

            # Save new dataframe
            new_label_path = "train_labels.csv"
            labels.to_csv(new_label_path, index=False)
            print(f"Patient removed: {patient_id}")

    print("Conversion raw data from .dcm to .npy: done")


def picking_slices(data, nb_slice, dim=2):
    """
    Select the slices to keep for a scan
    :param data: ndarray scan of a patient
    :param nb_slice: Number of slices that we want to keep
    :param dim: Dimension on which we will select slices
    :return: ndarray image array with a number of slices equal or inferior to nb_slice
    """

    # There are not enough slices, we just return the entire scan
    if nb_slice >= data.shape[dim]:
        return data
    else:
        mid = data.shape[dim] // 2
        # If we want only one slice, we just return the middle slice
        if nb_slice == 1:
            if dim == 0:
                return np.expand_dims(data[mid, :, :], axis=0)
            elif dim == 1:
                return np.expand_dims(data[:, mid, :], axis=1)
            else:
                return np.expand_dims(data[:, :, mid], axis=2)

        half_size = nb_slice // 2

        # Start index for slices, special case if nb_slice impair and data.shape pair
        if (data.shape[dim] % 2 == 0) and (nb_slice % 2 != 0):
            start = max(0, mid - half_size) + 1
        else:
            start = max(0, (mid - half_size))

        # Stop index for slices, special case if nb_slice impair and data.shape impair
        if (data.shape[dim] % 2 != 0) and (nb_slice % 2 != 0):
            stop = min(data.shape[dim], mid + half_size) + 1
        else:
            stop = min(data.shape[dim], (mid + half_size))

        if dim == 0:
            # Shape of nifti file: (nb_slices, height, width)
            return data[start:stop, :, :]
        elif dim == 1:
            # Shape of nifti file: (height, nb_slices, width)
            return data[:, start:stop, :]
        else:
            # Shape of nifti file: (height, width, nb_slices)
            return data[:, :, start:stop]


def pre_processing(path_to_data, path_to_save, number_of_slices, dimension, height=224, width=224,
                   standardization=True, normalization=False):
    """
    This function will apply pre-processing steps on the dataset:
        1 - Picking the desired number of slices in each scan,
        2 - Resizing to height x width
        3 - Apply standardization or normalization
    :param path_to_data: Path to the un-preprocessed data
    :param path_to_save: Path to save the pre-processed data
    :param number_of_slices: The number of slices that we want for our model
    :param dimension: 0, 1 or 2. Dimension on which we will apply every pre-processing steps
    :param height: height desired for the resizing
    :param width: width desired foe the resizing
    :param standardization: (By default) Boolean to apply standardization on scans
    :param normalization: Boolean to apply normalization
    """
    for patient_id in [i for i in os.listdir(path_to_data) if not i.startswith(".")]:
        for modality in MODALITIES:
            scan_path = (path_to_data/patient_id/modality).with_suffix(".npy")
            data = np.load(scan_path)

            # Selecting the desired slices in the scan
            scan = picking_slices(data, number_of_slices, dimension)

            # Resizing: interpolation for shrinking images: INTER_AREA
            if dimension == 0:
                scan = np.stack(
                    [cv2.resize(scan[i, :, :], (height, width), interpolation=cv2.INTER_AREA)
                     for i in range(scan.shape[dimension])], axis=0)
            elif dimension == 1:
                scan = np.stack(
                    [cv2.resize(scan[:, i, :], (height, width), interpolation=cv2.INTER_AREA)
                     for i in range(scan.shape[dimension])], axis=1)
            else:
                scan = np.stack(
                    [cv2.resize(scan[:, :, i], (height, width), interpolation=cv2.INTER_AREA)
                     for i in range(scan.shape[2])], axis=-1)

            # Standardization (used by default)
            if standardization:
                mean = np.mean(scan)
                std = np.std(scan)
                scan = (scan - mean) / std

            # Normalization
            if normalization:
                min_array = np.amin(scan)
                max_array = np.amax(scan)
                scan = (scan - min_array) / (max_array - min_array)

            # Input shape must be consistent for the dataset: so we do 0-padding
            if scan.shape[dimension] < number_of_slices:
                if dimension == 0:
                    padding = np.zeros((number_of_slices - scan.shape[dimension], height, width), dtype=int)
                    scan = np.concatenate((scan, padding), axis=0)

                elif dimension == 1:
                    padding = np.zeros((height, number_of_slices - scan.shape[dimension], width), dtype=int)
                    scan = np.concatenate((scan, padding), axis=1)

                else:
                    padding = np.zeros((height, width, number_of_slices - scan.shape[dimension]), dtype=int)
                    scan = np.concatenate((scan, padding), axis=-1)

            # Reshape format scan to be compatible with model:
            if dimension == 0:
                # No need for transpose in this situation : (C, H, W)
                final_scan = scan
            elif dimension == 1:
                # ==> from (H, C, W) to (C, H, W)
                final_scan = np.transpose(scan, (1, 0, 2))
            else:
                # ==> from (H, W, C) to (C, H, W)
                final_scan = np.transpose(scan, (2, 0, 1))

            save_path = path_to_save/patient_id
            save_path.mkdir(parents=True, exist_ok=True)
            # Save scan as .npy
            file_name = modality
            np.save(str(save_path/file_name), final_scan)
    return


if __name__ == "__main__":
    to_convert = True
    if to_convert:
        # Convert all .dcm files into .npy files while removing 0-padding in each scan
        converting_scans(RAW_DATASET_PATH)

    # Pre-processed the dataset & make all datasets
    # Sagittal plane, Coronal plane, Transversal plane => to match the LAS re-orientation from converting .dcm to .npy
    dimensions = ["Processed_Right_to_Left", "Processed_Posterior_to_Anterior", "Processed_Inferior_to_Superior"]
    nb_slices = [1, 3, 8, 16, 24, 32, 40, 48]
    for index_axis in range(len(dimensions)):
        for n_slices in nb_slices:
            dataset_path = Path("Dataset")
            current_path = dataset_path / (dimensions[index_axis] + "_" + str(n_slices))
            pre_processing(path_to_data=SAVE_CONVERTED_PATH, path_to_save=current_path, number_of_slices=n_slices,
                           dimension=index_axis)
