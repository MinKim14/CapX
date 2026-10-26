"""CSV recordings -> sliding windows, with per-wearer reference sets.

Each item is one window:

    sensor              : (window, 4)        the model uses channels [:, :2]
    relative_rotation   : (window, 24)       thumb + index joint rotations
    label               : (window,)          raw CSV codes; 0 is rest
    idx, window_idx     : which file and which frames the window came from

The per-wearer reference sets the capsules are built from come from
``label_batch_set`` -- one set per file, drawn at batch time by
``make_paired_set_collate`` -- not from the items themselves.

Splitting is per class and by time: the first 80 % of each gesture's repetitions
is ``train=True``, the last 20 % ``train=False``.

Parsing a 76-column CSV means running the landmark columns through
``geometry.get_relative_rotation``, which is slow, so the result is cached next
to the CSV as ``*_parsed.pkl`` and reused on every later run.
"""
import os
import csv
import pickle
import random

import numpy as np
import torch

from .geometry import (JOINT_FINGERS, axis_angle_to_quaternion,
                       get_relative_rotation, rotation_matrix_to_axis_angle)

# time + 4 sensor + 3 acc + 3 ori + label + (spare) + 21*3 hand-landmark columns
EXPECTED_NUM_FIELDS = 76


def data_augmentation(sensor, aug_parameter=None, aug_type="crop", normalize=False):
    """Shift / scale augmentation applied to a whole sensor sequence."""
    if aug_type == "shift":
        if aug_parameter is None:
            if normalize:
                shift_value = torch.rand(4).unsqueeze(0).float().to(sensor.device)
            else:
                shift_value = torch.FloatTensor(4).uniform_(-100, 100).to(sensor.device)
        else:
            shift_value = aug_parameter[0]

        new_sensor = sensor + shift_value
        return new_sensor, (shift_value, torch.zeros(4).float().to(sensor.device))

    elif aug_type == "scale":
        if aug_parameter is None:
            alpha = torch.rand(4).unsqueeze(0)
            alpha = alpha * 1.6 + 0.4
            rand_idx = torch.randint(0, sensor.size(0), (1, 1))
            init_sensor = sensor[rand_idx.squeeze()]
        else:
            alpha, init_sensor = aug_parameter

        grad_sensor = sensor - init_sensor.unsqueeze(0)
        grad_sensor = grad_sensor * alpha
        new_sensor = init_sensor + grad_sensor
        return new_sensor, (alpha, init_sensor)

    return sensor, None


class SensorDataset(torch.utils.data.Dataset):
    """Sensor + joint dataset with per-sample label sets for capsule fusion."""

    def __init__(
        self,
        file_list,
        window_size=32,
        normalize=True,
        train=True,
        label_set_size=100,
    ):
        self.resistance = []
        self.label_set_size = label_set_size
        self.aug_types = ["shift", "scale"]
        self.label_index = []
        self.hand_mark = []
        self.ref_relative_rotation = []

        self.window_size = window_size
        self.train = train
        self.normalize = normalize

        for file_path in file_list:
            self._load_file(file_path, normalize)

        self.sliding_time_window()
        self.aug_resistance = self.resistance

    @property
    def num_files(self):
        """How many recordings this dataset was built from."""
        return len(self.resistance)

    def _load_file(self, file_path, normalize):
        parsed_file_path = file_path.replace(".csv", "_parsed.pkl")

        if os.path.exists(parsed_file_path):
            with open(parsed_file_path, "rb") as f:
                parsed_data = pickle.load(f)
                file_resistance = parsed_data["resistance"]
                file_label_index = parsed_data["label_index"]
                file_hand_mark = parsed_data["hand_mark"]
                file_ref_relative_rotation = parsed_data["ref_relative_rotation"]
        else:
            file_resistance, file_label_index, file_hand_mark, \
                file_ref_relative_rotation = self._parse_csv(file_path)

            parsed_data = {
                "resistance": file_resistance,
                "label_index": file_label_index,
                "hand_mark": file_hand_mark,
                "ref_relative_rotation": file_ref_relative_rotation,
            }
            with open(parsed_file_path, "wb") as f:
                pickle.dump(parsed_data, f)

        if normalize:
            mode = normalize if isinstance(normalize, str) else "minmax"
            if mode == "minmax":
                min_res = np.amin(file_resistance, axis=0)
                max_res = np.amax(file_resistance, axis=0)
                span = np.where(max_res - min_res == 0, 1.0, max_res - min_res)
                file_resistance = (file_resistance - min_res) / span
            elif mode == "robust":
                med = np.median(file_resistance, axis=0)
                q1, q3 = np.percentile(file_resistance, [25, 75], axis=0)
                iqr = np.where(q3 - q1 == 0, 1.0, q3 - q1)
                file_resistance = (file_resistance - med) / iqr
            elif mode == "zscore":
                mu = np.mean(file_resistance, axis=0)
                sd = np.std(file_resistance, axis=0)
                sd = np.where(sd == 0, 1.0, sd)
                file_resistance = (file_resistance - mu) / sd
            else:
                raise ValueError(f"unknown normalize mode {mode!r}")

        self.resistance.append(np.asarray(file_resistance, dtype=np.float32))
        self.label_index.append(np.asarray(file_label_index).astype(np.int64))
        self.hand_mark.append(np.asarray(file_hand_mark, dtype=np.float32))
        self.ref_relative_rotation.append(
            np.asarray(file_ref_relative_rotation, dtype=np.float32)
        )

    def _parse_csv(self, file_path):
        """Parse a raw CSV into resistance / label / landmark / rotation arrays.

        Only runs when no cached ``*_parsed.pkl`` exists next to the CSV.
        """
        with open(file_path, "r") as f:
            data = list(csv.reader(f))

        file_resistance = []
        file_label_index = []
        file_hand_mark = []
        file_ref_relative_rotation = []
        for i, line in enumerate(data):
            if i == 0:                        # header row
                continue

            parsed = self.parse_line(line)
            if parsed is None:
                continue

            sensor, hand_mark, key_label = parsed
            rotations = get_relative_rotation(hand_mark, JOINT_FINGERS)
            quats = torch.stack([
                axis_angle_to_quaternion(rotation_matrix_to_axis_angle(
                    torch.from_numpy(rotations[finger])))
                for finger in JOINT_FINGERS
            ], dim=0).numpy()

            file_resistance.append(sensor)
            file_label_index.append(key_label)
            file_hand_mark.append(hand_mark)
            file_ref_relative_rotation.append(quats)

        file_resistance = np.array(file_resistance).squeeze()
        file_label_index = np.array(file_label_index).squeeze()
        file_hand_mark = np.array(file_hand_mark).squeeze()
        file_ref_relative_rotation = (
            np.array(file_ref_relative_rotation)
            .squeeze()
            .reshape(file_resistance.shape[0], -1)
        )
        return (file_resistance, file_label_index, file_hand_mark,
                file_ref_relative_rotation)

    def parse_line(self, line):
        """One CSV row -> (4 sensor channels, 21x3 landmarks, label code).

        Returns None for a short or partially empty row, which is how dropped
        camera frames appear in a recording.
        """
        if len(line) < EXPECTED_NUM_FIELDS or "" in line:
            return None
        sensor = np.array([float(x) for x in line[1:5]]).reshape(-1, 4)
        hand_mark = np.array([float(x) for x in line[13:]]).reshape(-1, 3)
        return sensor, hand_mark, float(line[11])

    def apply_augmentation(self):
        self.aug_resistance = []
        for resistance in self.resistance:
            aug_type = random.choice(self.aug_types)
            augmented = data_augmentation(
                torch.from_numpy(resistance).float(),
                aug_type=aug_type,
                normalize=self.normalize,
            )[0].numpy()
            self.aug_resistance.append(augmented)

    def sliding_time_window(self):
        self.total_index = []
        self.st_idx = [0]

        for i, resistance in enumerate(self.resistance):
            idx_list = {}
            for idx in self.label_index[i]:
                if idx not in idx_list:
                    idx_list[idx] = 0

            for idx in idx_list:
                length = len(self.label_index[i][self.label_index[i] == idx]) * 0.8
                idx_list[idx] = int(length)

            self.st_idx.append(self.st_idx[-1] + len(resistance))

            for j in range(len(resistance) - self.window_size):
                st = j
                ed = min(j + self.window_size, len(resistance))

                if ed - st == self.window_size:
                    idx_list[self.label_index[i][ed]] -= 1

                    if self.train == "all":
                        self.total_index.append((i, st, ed))
                    elif self.train and idx_list[self.label_index[i][ed]] > 0:
                        self.total_index.append((i, st, ed))
                    elif not self.train and idx_list[self.label_index[i][ed]] <= 0:
                        self.total_index.append((i, st, ed))

    def label_batch_set(self, batch_idx, set_size=None, aug=False, span=0):
        """Sample reference sets of (resistance, joint) windows per file.

        Returns tensors of shape (len(batch_idx), set_size, window, channels).
        Used to build capsules for a reference user.

        ``span``: if >0, draw the reference windows from a random CONTIGUOUS
        stretch of ``span`` frames instead of uniformly across the whole
        recording. Deployment builds capsules from one short calibration
        recording (90 s ~ 3000 frames at ~34 Hz), so uniform-across-file draws
        hand training a reference set no deployment can supply; this makes the
        training reference set the same shape as the calibration one.
        """
        resistance_set = []
        joint_set = []

        if set_size == "all":
            for i in batch_idx:
                size = self.resistance[i].shape[0] - self.window_size
                source = self.aug_resistance[i] if aug else self.resistance[i]
                ith_set = np.array(
                    [source[j: j + self.window_size] for j in range(size)]
                )
                ith_joint = np.array(
                    [
                        self.ref_relative_rotation[i][j: j + self.window_size]
                        for j in range(size)
                    ]
                )
                resistance_set.append(ith_set)
                joint_set.append(ith_joint)
        else:
            if set_size is None:
                label_set_size = np.random.randint(100, 150)
            else:
                label_set_size = set_size

            for i in batch_idx:
                n_start = self.resistance[i].shape[0] - self.window_size
                if span and span < n_start:
                    st = np.random.randint(0, n_start - span)
                    random_idx = st + np.random.choice(span, label_set_size)
                else:
                    random_idx = np.random.choice(n_start, label_set_size)
                source = self.aug_resistance[i] if aug else self.resistance[i]
                ith_set = np.array(
                    [source[j: j + self.window_size] for j in random_idx]
                )
                ith_joint = np.array(
                    [
                        self.ref_relative_rotation[i][j: j + self.window_size]
                        for j in random_idx
                    ]
                )
                resistance_set.append(ith_set)
                joint_set.append(ith_joint)

        return (
            torch.from_numpy(np.stack(resistance_set)),
            torch.from_numpy(np.stack(joint_set)),
        )

    def __len__(self):
        return len(self.total_index)

    def __getitem__(self, idx):
        i, st, ed = self.total_index[idx]

        return {
            "sensor": self.aug_resistance[i][st:ed],
            "relative_rotation": self.ref_relative_rotation[i][st:ed],
            "label": self.label_index[i][st:ed],
            "idx": np.array([i]),
            "window_idx": np.arange(self.st_idx[i] + st, self.st_idx[i] + ed),
        }


class PairedFileBatchSampler(torch.utils.data.Sampler):
    """Yield batches whose windows come from exactly TWO different source files.

    Each batch is half one wearer, half another, so a loss term can compare
    samples ACROSS wearers -- the thing ``SingleFileBatchSampler`` makes
    structurally impossible. Pairing is redrawn every epoch.
    """

    def __init__(self, dataset, batch_size, shuffle=True, wearers=2):
        from collections import defaultdict
        assert batch_size % wearers == 0, "batch must split evenly across wearers"
        self.wearers = wearers
        self.half = batch_size // wearers
        self.shuffle = shuffle
        self.file_to_indices = defaultdict(list)
        for sample_idx, (file_i, _st, _ed) in enumerate(dataset.total_index):
            self.file_to_indices[file_i].append(sample_idx)

    def _make_batches(self):
        import random as _random
        halves = []
        for fid, idxs in self.file_to_indices.items():
            idxs = list(idxs)
            if self.shuffle:
                _random.shuffle(idxs)
            for j in range(0, len(idxs) - self.half + 1, self.half):
                halves.append((fid, idxs[j:j + self.half]))
        if self.shuffle:
            _random.shuffle(halves)
        batches = []
        i = 0
        k = self.wearers
        while i + k <= len(halves):
            used = set()
            ok = True
            for slot in range(i, i + k):
                if halves[slot][0] in used:
                    for j in range(slot + 1, len(halves)):
                        if halves[j][0] not in used:
                            halves[slot], halves[j] = halves[j], halves[slot]
                            break
                    else:
                        ok = False
                        break
                used.add(halves[slot][0])
            if not ok:
                break
            batches.append(sum((halves[slot][1] for slot in range(i, i + k)), []))
            i += k
        return batches

    def __iter__(self):
        yield from self._make_batches()

    def __len__(self):
        return len(self._make_batches())


def make_paired_set_collate(dataset, set_size=None, aug=False, span=0,
                            neighbor=0, neighbor_min=16):
    """Collate for ``PairedFileBatchSampler``: stacks per-window fields, builds
    one reference set PER FILE (two per batch) and a per-sample index into
    them, so each sample is conditioned on its own wearer's capsules.
    """
    from torch.utils.data import default_collate
    if set_size is None:
        set_size = dataset.label_set_size

    def collate(samples):
        keys = ["sensor", "relative_rotation", "label", "idx"]
        out = {k: default_collate([s[k] for s in samples]) for k in keys}
        file_ids = sorted({int(s["idx"][0]) for s in samples})
        ref_sensor, ref_joint = dataset.label_batch_set(file_ids, set_size,
                                                        aug=aug, span=span)
        out["ref_set_sensor"] = ref_sensor
        out["ref_set_joint"] = ref_joint
        if neighbor:
            nbr = []
            for smp in samples:
                fi = int(smp["idx"][0])
                st = int(smp["window_idx"][0] - dataset.st_idx[fi])
                lim = len(dataset.aug_resistance[fi]) - dataset.window_size
                d = np.random.randint(neighbor_min, neighbor + 1)
                d = d if np.random.rand() < 0.5 else -d
                st2 = min(max(st + d, 0), max(lim, 0))
                nbr.append(dataset.aug_resistance[fi][st2:st2 + dataset.window_size])
            out["sensor_neighbor"] = torch.as_tensor(
                np.stack(nbr), dtype=torch.float32)
        pos = {f: i for i, f in enumerate(file_ids)}
        out["ref_index"] = torch.tensor(
            [pos[int(s["idx"][0])] for s in samples], dtype=torch.long)
        return out

    return collate

