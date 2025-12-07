# model_wrapper.py
import torch
import numpy as np
from common.model import TemporalModel
from common.h36m_dataset import Human36mDataset


class ModelWrapper:
    def __init__(self, checkpoint_path='weights/checkpoint.pth.tar',
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.dataset = Human36mDataset()

        # Initialize the model using the TemporalModel from model.py
        self.model = TemporalModel(
            num_joints_in=self.dataset.keypoints_shape[1],
            in_features=2,
            num_joints_out=self.dataset.keypoints_shape[1],
            filter_widths=[3, 3, 3, 3, 3],
            causal=False,
            dropout=0.25,
            channels=1024
        ).to(device)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_pos'])
        self.model.eval()

        # Define normalization parameters
        # self.mean = self.normalizer.mean
        # self.std = self.normalizer.std

    # def _normalize(self, keypoints):
    #     """Normalize 2D keypoints"""
    #     keypoints = np.array(keypoints)
    #     keypoints = (keypoints - self.mean) / self.std
    #     return keypoints.astype(np.float32)

    def _pad_frames(self, keypoints, window_size=243):
        """Pad frames to match model's temporal context"""
        if len(keypoints) < window_size:
            padding = window_size - len(keypoints)
            keypoints = np.pad(keypoints, ((padding//2, padding - padding//2), (0, 0)),
                               mode='reflect')
        return keypoints[-window_size:]

    def infer(self, keypoints):
        """Infer 3D pose from 2D keypoints"""
        # Preprocessing
        keypoints = self._normalize(keypoints)
        keypoints = self._pad_frames(keypoints)

        # Convert to tensor
        inputs = torch.from_numpy(keypoints).unsqueeze(0).to(self.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.model(inputs)

        # Postprocessing
        predicted_3d = outputs.squeeze(0).cpu().numpy()
        return predicted_3d

    def batch_infer(self, keypoints_list):
        """Infer 3D poses for a list of 2D keypoints"""
        return [self.infer(keypoints) for keypoints in keypoints_list]
