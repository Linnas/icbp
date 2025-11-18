import pandas as pd
import numpy as np
import re

def load_labels_from_csv(label_csv_path: str):
    # read without header and name the columns
    df = pd.read_csv(label_csv_path, header=None, names=["patient_id", "label"])

    # extract numeric part of patient_id (e.g., "P103" -> 103)
    df["pid_num"] = df["patient_id"].apply(
        lambda x: int(re.search(r"(\d+)", str(x)).group(1))
    )

    # sort by numeric patient ID
    df = df.sort_values("pid_num").reset_index(drop=True)

    patient_ids = df["patient_id"].to_numpy()          # e.g. ["P1","P2",...]
    labels = df["label"].to_numpy().astype(np.int64)   # e.g. [0,1,1,0,...]

    return patient_ids, labels, df

def build_fm_arrays_from_patient_dicts(patient_ids, fm_feature_dicts):
    """
    patient_ids: array/list of patient IDs in desired order (from label CSV)
    fm_feature_dicts: dict[fm_name -> dict[patient_id -> embedding_vector]]
                      e.g. {"scgpt": scgpt_embeddings, ...}

    returns: fm_arrays dict[fm_name -> np.ndarray of shape [N, dim_i]]
    """
    fm_arrays = {}
    for fm_name, features_by_pid in fm_feature_dicts.items():
        arr_list = []
        for pid in patient_ids:
            if pid not in features_by_pid:
                raise KeyError(f"{pid} missing in features for FM {fm_name}")
            arr_list.append(features_by_pid[pid])
        fm_arrays[fm_name] = np.stack(arr_list, axis=0)
    return fm_arrays

