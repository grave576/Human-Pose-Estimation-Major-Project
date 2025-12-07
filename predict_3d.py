import torch
import numpy as np
from common.model import TemporalModel
from common.generators import UnchunkedGenerator


def load_model(checkpoint_path):
    model = TemporalModel(
        17, 2, 17, filter_widths=[3, 3, 3, 3, 3], causal=False
    )
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_pos'])
    model.eval()
    return model


def predict_3d_poses(model, keypoints_2d):
    if keypoints_2d.ndim == 4 and keypoints_2d.shape[0] == 1:
        keypoints_2d = keypoints_2d[0]

    print("Final keypoints_2d shape (should be T,17,2):", keypoints_2d.shape)

    if keypoints_2d.shape[1] != model.num_joints_in:
        raise ValueError(
            f"Expected {model.num_joints_in} joints, got {keypoints_2d.shape[1]}"
        )

    gen = UnchunkedGenerator(
        cameras=None,
        poses_3d=None,
        poses_2d=[keypoints_2d],
        pad=121 // 2
    )

    batch_cam, batch_3d, batch_2d = next(gen.next_epoch())
    print(f"Generator output batch_2d shape: {batch_2d.shape}")

    batch_2d = torch.from_numpy(batch_2d).float()

    inputs_2d = batch_2d  # shape: (1, T, 17, 2)

    print("Input shape to model:", inputs_2d.shape)
    print("Model expects num_joints_in:", model.num_joints_in)

    with torch.no_grad():
        prediction = model(inputs_2d)

    print("Model output shape:", prediction.shape)
    return prediction
