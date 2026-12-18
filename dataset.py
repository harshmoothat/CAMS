# [CHANGED] Only the precomputed-embedding dataset (scenes.csv) is used; RAVDESS code removed.
from scenes_embeddings import SceneEmbeddings


def get_scenes_set(opt, split):
    return SceneEmbeddings(opt.csv_path, split, root=opt.embed_root, audio_dim=opt.audio_dim,
                           video_dim=opt.video_dim, n_frames=opt.sample_duration, audio_len=opt.audio_len)


def get_training_set(opt, spatial_transform=None, audio_transform=None):
    return get_scenes_set(opt, opt.train_split)


def get_validation_set(opt, spatial_transform=None, audio_transform=None):
    return get_scenes_set(opt, opt.val_split)


def get_test_set(opt, spatial_transform=None, audio_transform=None):
    assert opt.test_subset in ['val', 'test']
    return get_scenes_set(opt, opt.val_split if opt.test_subset == 'val' else opt.test_split)
