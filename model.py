'''
This code is based on https://github.com/okankop/Efficient-3DCNNs
'''

from torch import nn

from models import multimodalcnn

def generate_model(opt):
    assert opt.model in ['multimodalcnn']

    if opt.model == 'multimodalcnn':
        # [CHANGED] CAMS fusion on pretrained embeddings (CAMS feature extraction replaced by a projection)
        model = multimodalcnn.MultiModalCNN(opt.n_classes, fusion = opt.fusion, seq_length = opt.sample_duration, num_heads=opt.num_heads,
                                            in_dim_audio=opt.audio_dim, in_dim_video=opt.video_dim, n_tokens=opt.n_tokens)


    if opt.device != 'cpu':
        model = model.to(opt.device)
        model = nn.DataParallel(model, device_ids=None)
        pytorch_total_params = sum(p.numel() for p in model.parameters() if
                               p.requires_grad)
        print("Total number of trainable parameters: ", pytorch_total_params)


    return model, model.parameters()

