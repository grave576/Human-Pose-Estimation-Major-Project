# extract_2d_keypoints.py
import cv2
import mediapipe as mp
import numpy as np


def extract_2d_keypoints(video_path):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False)
    cap = cv2.VideoCapture(video_path)

    keypoints = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            frame_keypoints = []
            for lm in results.pose_landmarks.landmark:
                frame_keypoints.append([lm.x, lm.y])
            keypoints.append(frame_keypoints)

    cap.release()
    keypoints = np.array(keypoints)
    return keypoints  # shape: (num_frames, 33, 2)


# mapper.py


def mediapipe_to_h36m(mp_kpts):
    # MediaPipe to H36M mapping
    h36m_indices = [
        24,  # Hip (approximated as midpoint of left and right hips)
        24,  # Right Hip
        26,  # Right Knee
        28,  # Right Ankle
        23,  # Left Hip
        25,  # Left Knee
        27,  # Left Ankle
        12,  # Spine (midpoint of shoulders)
        8,   # Thorax (midpoint of shoulders and hips)
        1,   # Neck (approximated as nose)
        0,   # Head Top (approximated as nose)
        11,  # Left Shoulder
        13,  # Left Elbow
        15,  # Left Wrist
        12,  # Right Shoulder
        14,  # Right Elbow
        16   # Right Wrist
    ]

    # Calculate midpoint for Hip and Spine
    if mp_kpts.ndim == 3:
        hip_mid = (mp_kpts[:, 23] + mp_kpts[:, 24]) / 2
        spine_mid = (mp_kpts[:, 11] + mp_kpts[:, 12]) / 2
        thorax_mid = (mp_kpts[:, 11] + mp_kpts[:, 12] +
                      mp_kpts[:, 23] + mp_kpts[:, 24]) / 4
        h36m_kpts = mp_kpts[:, h36m_indices]
        h36m_kpts[:, 0] = hip_mid
        h36m_kpts[:, 7] = spine_mid
        h36m_kpts[:, 8] = thorax_mid
    elif mp_kpts.ndim == 4:
        hip_mid = (mp_kpts[:, :, 23] + mp_kpts[:, :, 24]) / 2
        spine_mid = (mp_kpts[:, :, 11] + mp_kpts[:, :, 12]) / 2
        thorax_mid = (mp_kpts[:, :, 11] + mp_kpts[:, :, 12] +
                      mp_kpts[:, :, 23] + mp_kpts[:, :, 24]) / 4
        h36m_kpts = mp_kpts[:, :, h36m_indices]
        h36m_kpts[:, :, 0] = hip_mid
        h36m_kpts[:, :, 7] = spine_mid
        h36m_kpts[:, :, 8] = thorax_mid
    else:
        raise ValueError("Unexpected keypoint shape")

    return h36m_kpts
