"""
[NEW FILE, next to dataset.py] Dataset for precomputed embeddings listed in scenes.csv
(columns: scene_id, source_id, audio_path, video_path, label, split).

Returns (audio, video, target), like datasets/ravdess.py, with
    audio : (Na, audio_dim)   one vector per scene -> (1, audio_dim); a sequence -> (audio_len, audio_dim)
    video : (Nv, video_dim)   one vector per scene -> (1, video_dim); a sequence -> (sample_duration, video_dim)
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.utils.data as data


def load_array(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        x = np.load(path)
    elif ext == '.npz':
        z = np.load(path)
        x = z[z.files[0]]
    elif ext in ('.pt', '.pth'):
        x = torch.load(path, map_location='cpu')
        x = x.detach().float().numpy() if torch.is_tensor(x) else np.asarray(x)
    else:
        raise ValueError('Unsupported embedding file type: {}'.format(path))
    return np.asarray(x, dtype=np.float32).squeeze()


def to_steps(x, dim, path, kind):
    """-> (N, dim). A vector (dim,) -> (1, dim); (dim, N) is transposed to (N, dim)."""
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError('{}: {} embedding must be (dim,) or (steps, dim), got {}'.format(path, kind, x.shape))
    if x.shape[1] != dim and x.shape[0] == dim:
        x = x.T
    if x.shape[1] != dim:
        raise ValueError('{}: expected {} embedding size {} (set --{}_dim), got {}'.format(path, kind, dim, kind, x.shape))
    return x


def fix_len(x, T):
    """Pad with zeros / crop a sequence (N, dim) to T steps."""
    if x.shape[0] >= T:
        return x[:T]
    return np.pad(x, ((0, T - x.shape[0]), (0, 0)))


def resample(x, n):
    """Pick n steps uniformly (as the RAVDESS preprocessing picks frames)."""
    if x.shape[0] == n:
        return x
    idx = np.linspace(0, x.shape[0] - 1, n).round().astype(int)
    return x[idx]


class SceneEmbeddings(data.Dataset):
    def __init__(self, csv_path, subset, root='', audio_dim=768, video_dim=768, n_frames=15, audio_len=None):
        df = pd.read_csv(csv_path)
        df['split'] = df['split'].astype(str).str.strip().str.lower()
        # label -> index, computed on the WHOLE csv so it is identical for train/val/test
        self.classes = sorted(df['label'].unique().tolist())
        self.label2idx = {l: i for i, l in enumerate(self.classes)}
        self.root, self.audio_dim, self.video_dim = root, audio_dim, video_dim
        self.n_frames, self.audio_len = n_frames, audio_len

        self.data = df[df['split'] == subset.lower()].reset_index(drop=True)
        if len(self.data) == 0:
            raise ValueError("No rows with split == '{}'. Splits in csv: {}".format(
                subset, df['split'].unique().tolist()))
        print('{}: {} samples, {} classes {}'.format(subset, len(self.data), len(self.classes), self.label2idx))

    def _path(self, p):
        return p if os.path.isabs(p) or not self.root else os.path.join(self.root, p)

    def __getitem__(self, index):
        r = self.data.iloc[index]
        ap, vp = self._path(r['audio_path']), self._path(r['video_path'])
        audio = to_steps(load_array(ap), self.audio_dim, ap, 'audio')
        video = to_steps(load_array(vp), self.video_dim, vp, 'video')
        if audio.shape[0] > 1:                       # sequences only: make lengths equal for batching
            if self.audio_len is None:
                raise ValueError('{}: audio is a sequence {}; set --audio_len to pad/crop it'.format(ap, audio.shape))
            audio = fix_len(audio, self.audio_len)
        if video.shape[0] > 1:
            video = resample(video, self.n_frames)
        target = self.label2idx[r['label']]
        return torch.from_numpy(np.ascontiguousarray(audio)), torch.from_numpy(np.ascontiguousarray(video)), target

    def __len__(self):
        return len(self.data)
