import time
import copy
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import DataLoader
import itertools
import MRIDataset
import vgg16
import torch.multiprocessing as mp


def earlystopping_callback(monitor, best_perf, current_val_loss, current_val_acc, current_patience):
    """
    Check performance for EarlyStopping
    :param monitor: String indicating which metric to track
    :param best_perf: Float, the best performance overall
    :param current_val_loss: Current loss on validation set
    :param current_val_acc: Current accuracy on validation set
    :param current_patience: Current patience
    :return: A flag to save the current model or not, current best performance and updated patience
    """
    # Flag to save or not (deepcopy) model
    deepcopy_new_model = False

    # If we are at the first epoch
    if best_perf is None:
        # Monitor on val_loss
        if monitor == "val_loss":
            best_perf = current_val_loss

        # Monitor on val_acc
        elif monitor == "val_acc":
            best_perf = current_val_acc

        deepcopy_new_model = True
        current_patience = 0

    else:
        if monitor == "val_loss":
            # Check if new best perf
            if current_val_loss < best_perf:
                best_perf = current_val_loss
                deepcopy_new_model = True
                current_patience = 0
            else:
                # Increment patience
                current_patience += 1

        elif monitor == "val_acc":
            if current_val_acc > best_perf:
                best_perf = current_val_acc
                deepcopy_new_model = True
                current_patience = 0
            else:
                current_patience += 1

    return deepcopy_new_model, best_perf, current_patience


def saving_groundtruth_predictions(val_loader, test_loader, final_model, device_run, path_to_save, namefile):
    """
    After reloading the parameters of the best epoch, evaluating model on validation set and test set and saving
    ground truth and predictions
    :param val_loader: Validation Dataloader
    :param test_loader: Test Dataloader
    :param final_model: Model with the correct weights
    :param device_run: Device to run model
    :param path_to_save: Path to save the .csv file
    :param namefile: String, part of the name for the file
    """
    # Put model on evaluation mode
    final_model.eval()

    all_val_ids = []
    all_val_y_true = []
    all_val_preds = []
    with torch.no_grad():
        for val_inputs, val_labels in val_loader:
            val_inputs = [i.to(device_run) for i in val_inputs]
            val_ids, val_y_true = val_labels

            # Get predictions
            val_predictions = final_model.forward(val_inputs)
            _, val_preds = torch.max(val_predictions, 1)

            all_val_ids.extend(val_ids)
            all_val_y_true.extend(val_y_true)
            all_val_preds.extend(val_preds.cpu())

    # Saving ids, ground_truth, and predictions for validation set
    df = pd.DataFrame({
        "ids": all_val_ids,
        "ground_truth": all_val_y_true,
        "predictions": all_val_preds
    })
    val_namefile = namefile + "_cvVal.csv"
    save_path = path_to_save / val_namefile
    df.to_csv(save_path, index=False)

    all_test_ids = []
    all_test_y_true = []
    all_test_preds = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = [i.to(device_run) for i in inputs]
            test_ids, test_y_true = labels

            # Get predictions
            test_predictions = final_model.forward(inputs)
            _, test_preds = torch.max(test_predictions, 1)

            all_test_ids.extend(test_ids)
            all_test_y_true.extend(test_y_true)
            all_test_preds.extend(test_preds.cpu())

    # Saving ids, ground_truth, and predictions for validation set
    df = pd.DataFrame({
        "ids": all_test_ids,
        "ground_truth": all_test_y_true,
        "predictions": all_test_preds
    })
    test_namefile = namefile + "_cvTest.csv"
    save_path = path_to_save / test_namefile
    df.to_csv(save_path, index=False)
    return


def run_multimodal_cv(parameters, data_path, n_folds, device_run, scheduler_on=False):
    """
    Run a cross-validation with a multimodal approach
    :param parameters: Dict of hyperparameters for model and training
    :param data_path: Path to load Dataset
    :param n_folds: Int, number of folds for the cross-validation
    :param device_run: String, device to run the model
    :param scheduler_on: Boolean, True to activate CosineAnnealingWarmRestarts scheduler
    :return: The first dict contain only essential results (last epoch) and the second contain every results
    """
    # Load file with labels
    df_train = pd.read_csv("train_labels.csv").copy()

    # Test set
    df_test = pd.concat(
        [df_train.loc[df_train["MGMT_value"] == 0].sample(frac=0.2, random_state=52),
         df_train.loc[df_train["MGMT_value"] == 1].sample(frac=0.2, random_state=52)]
    )

    # Remove indexes of test set to make train set
    df_train.drop(list(df_test.index.values), inplace=True)

    # Create DataLoader
    test_loader = DataLoader(MRIDataset.MRIDataset(root_path=data_path,
                                                   labels=df_test,
                                                   modality=parameters["modality"]),
                             batch_size=parameters["batch_size"],
                             num_workers=parameters["num_workers"],
                             pin_memory=True)

    skf = StratifiedKFold(n_splits=n_folds)

    # One cv_run with transfer learning and one without
    for transfer_learning_status in ["transfer_learning_on", "transfer_learning_off"]:
        fold_no = 0

        print("Start cross-validation...")
        start_time = time.time()
        for train_idx, val_idx in skf.split(X=df_train.iloc[:, 0], y=df_train.iloc[:, 1]):

            # Create train and validation DataLoader based on folds
            train_loader = DataLoader(MRIDataset.MRIDataset(root_path=data_path,
                                                            labels=df_train.iloc[train_idx],
                                                            modality=parameters["modality"]),
                                      batch_size=parameters["batch_size"], num_workers=parameters["num_workers"],
                                      shuffle=True, pin_memory=True)

            validation_loader = DataLoader(MRIDataset.MRIDataset(root_path=data_path,
                                                                 labels=df_train.iloc[val_idx],
                                                                 modality=parameters["modality"]),
                                           batch_size=parameters["batch_size"], num_workers=parameters["num_workers"],
                                           shuffle=False, pin_memory=True)

            # Initialize model
            if transfer_learning_status == "transfer_learning_on":
                model = vgg16.MyVGG16(number_channel=parameters["nb_slices"], type_fusion=parameters["type_fusion"],
                                      number_modality=len(parameters["modality"]), transfer_learning=True)
            else:
                model = vgg16.MyVGG16(number_channel=parameters["nb_slices"], type_fusion=parameters["type_fusion"],
                                      number_modality=len(parameters["modality"]), transfer_learning=False)
            model.to(device_run)

            # Loss function and optimizer
            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
            if scheduler_on:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=20)
                iters = len(train_loader)

            # Variables for EarlyStopping
            best_model = None
            final_epoch = 0
            best_perf = None
            current_patience = 0

            # Train model
            print(f"Training for fold {fold_no}...")
            for e in range(parameters["epochs_max"]):
                train_acc = 0.0
                train_loss = 0.0
                val_acc = 0.0
                val_loss = 0.0
                model.train()

                # Training set
                for inputs, labels in train_loader:
                    inputs = [i.to(device_run) for i in inputs]
                    _, y_true = labels
                    y_true = y_true.to(device_run)

                    outputs = model.forward(inputs)
                    loss = criterion(outputs, y_true)

                    # Backpropagation
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    # If Scheduler is on
                    if scheduler_on:
                        scheduler.step((e + 1) / iters)

                    # Computing loss and accuracy - Train
                    _, preds = torch.max(outputs, 1)
                    train_acc += torch.sum(preds == y_true.data)  # Accuracy
                    train_loss += loss.item()  # Loss

                # Validation set
                model.eval()
                with torch.no_grad():
                    for val_inputs, val_labels in validation_loader:
                        val_inputs = [i.to(device_run) for i in val_inputs]
                        _, val_y_true = val_labels
                        val_y_true = val_y_true.to(device_run)

                        val_outputs = model.forward(val_inputs)
                        val_loss = criterion(val_outputs, val_y_true)

                        # Computing loss and accuracy - Validation
                        _, val_preds = torch.max(val_outputs, 1)
                        val_acc += torch.sum(val_preds == val_y_true.data)
                        val_loss += val_loss.item()

                # Compute metrics
                train_acc = (train_acc.float() / len(train_loader.dataset)).cpu().item()
                val_acc = (val_acc.float() / len(validation_loader.dataset)).cpu().item()

                # EarlyStopping
                flag_save_model, best_perf, current_patience = earlystopping_callback(monitor=parameters["monitor_es"],
                                                                                      best_perf=best_perf,
                                                                                      current_val_loss=val_loss,
                                                                                      current_val_acc=val_acc,
                                                                                      current_patience=current_patience)

                if flag_save_model:
                    best_model = copy.deepcopy(model.state_dict())
                    final_epoch = e + 1

                if parameters["patience_es"] == current_patience:
                    print(f"\nPatience limit is reached ({current_patience}), so training of model is stopped")
                    break

            # Training is over and reload models parameters at best epoch
            if not final_epoch == 0:
                model.load_state_dict(best_model)

            # Save ground truth and predictions for validation and test sets
            modality_name = str(parameters["modality"]).replace("[", "").replace("]", "").replace("'", "").replace(", ", "_")
            path_to_save = Path(f'raw_results/{parameters["model"]}/multimodal_approach/{parameters["type_fusion"]}/{parameters["plane"]}/{modality_name}/{parameters["nb_slices"]}/')
            path_to_save.mkdir(parents=True, exist_ok=True)
            if transfer_learning_status == "transfer_learning_on":
                namefile = "with_transfer_learning_fold" + str(fold_no)
            else:
                namefile = "no_transfer_learning_fold" + str(fold_no)

            saving_groundtruth_predictions(val_loader=validation_loader, test_loader=test_loader, final_model=model,
                                           device_run=device_run, path_to_save=path_to_save, namefile=namefile)
            fold_no += 1

        training_time = time.time() - start_time
        print(f"Execution time: {training_time // 60} min {training_time % 60} s")
    return


def multiprocessing_process(gpu_id):
    root_data_path = Path("Dataset")
    namefolder_axis = ["Processed_Right_to_Left", "Processed_Posterior_to_Anterior", "Processed_Inferior_to_Superior"]
    planes_name = ["Sagittal", "Coronal", "Axial"]
    axis_to_use = [i for i in range(len(namefolder_axis))]
    list_nb_slices = [1, 3, 8, 16, 24, 32]

    list_modalities = ["FLAIR", "T1w", "T1wCE", "T2w"]
    all_multimodalities = []
    for r in range(2, len(list_modalities) + 1):
        all_multimodalities.extend(itertools.combinations(list_modalities, r))
    nb_gpus = 4
    b = len(all_multimodalities) // nb_gpus
    r = len(all_multimodalities) % nb_gpus

    # Models to train are spread through all available gpus
    sub_lists = []
    start = 0
    for i in range(nb_gpus):
        end = start + b + (1 if i < r else 0)
        sub_lists.append(all_multimodalities[start:end])
        start = end

    current_modaltiies = sub_lists[gpu_id]
    all_combinations = list(itertools.product(current_modaltiies, axis_to_use, list_nb_slices))

    for modalities, index_axis, nb_slices in all_combinations:
        plane = planes_name[index_axis]
        for type_fusion in ["early_fusion", "intermediate_fusion", "late_fusion"]:
            hyper_parameters = {"model": "vgg16",
                                "modality": list(modalities),
                                "batch_size": 16,
                                "num_workers": 2,
                                "axis": index_axis,
                                "plane": plane,
                                "nb_slices": nb_slices,
                                "type_fusion": type_fusion,
                                "lr": 0.00001,
                                "monitor_es": "val_acc",
                                "epochs_max": 200,
                                "patience_es": 30}

            current_data_path = root_data_path / (namefolder_axis[index_axis] + "_" + str(nb_slices))

            run_multimodal_cv(parameters=hyper_parameters, data_path=current_data_path, n_folds=5, device_run=gpu_id,
                              scheduler_on=False)
    return


if __name__ == "__main__":
    # Multiple models are trained in parallel
    mp.set_start_method("spawn")
    num_gpus = torch.cuda.device_count()

    processes = []
    for gpu_id in range(num_gpus):
        p = mp.Process(target=multiprocessing_process, args=(gpu_id,))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
