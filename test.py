import streamlit as st
import cv2
import numpy as np
import torch
import tempfile
import os
import subprocess
import json
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time

# Import VideoPose3D components (assuming they're in the same directory structure)
try:
    from common.model import TemporalModel, TemporalModelOptimized1f
    from common.camera import *
    from common.generators import UnchunkedGenerator
    from common.utils import deterministic_random
    VIDEOPOSE3D_AVAILABLE = True
except ImportError:
    VIDEOPOSE3D_AVAILABLE = False
    st.error("VideoPose3D modules not found. Please ensure the VideoPose3D code is in the correct directory structure.")

# Configure Streamlit page
st.set_page_config(
    page_title="VideoPose3D Demo",
    page_icon="🏃‍♂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🏃‍♂️ VideoPose3D: Real-time 3D Human Pose Estimation")
st.markdown("""
Upload a video to see real-time 3D human pose estimation using VideoPose3D.
The application will extract 2D keypoints and estimate 3D poses frame by frame.
""")

# Sidebar configuration
st.sidebar.header("Configuration")

# Model settings
model_path = st.sidebar.text_input(
    "Model Checkpoint Path",
    value="checkpoint/pretrained_h36m_cpn.bin",
    help="common/model.py"
)

# Video processing settings
st.sidebar.subheader("Video Processing")
frame_skip = st.sidebar.slider(
    "Frame Skip", 1, 10, 1, help="Process every Nth frame")
max_frames = st.sidebar.slider("Max Frames to Process", 163, 500, 200)


# Visualization settings
st.sidebar.subheader("Visualization")
show_skeleton = st.sidebar.checkbox("Show 3D Skeleton", True)
show_trajectory = st.sidebar.checkbox("Show Trajectory", True)
animation_speed = st.sidebar.slider("Animation Speed (ms)", 50, 500, 100)

# Human pose skeleton connections for visualization
SKELETON_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3),  # Right leg
    (0, 4), (4, 5), (5, 6),  # Left leg
    (0, 7), (7, 8), (8, 9), (9, 10),  # Spine to head
    (8, 11), (11, 12), (12, 13),  # Right arm
    (8, 14), (14, 15), (15, 16)   # Left arm
]

JOINT_NAMES = [
    'Hip', 'RHip', 'RKnee', 'RFoot', 'LHip', 'LKnee', 'LFoot',
    'Spine', 'Thorax', 'Neck/Nose', 'Head', 'RShoulder', 'RElbow',
    'RWrist', 'LShoulder', 'LElbow', 'LWrist'
]


class VideoPose3DProcessor:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.load_model()

    def load_model(self):
        """Load the pre-trained VideoPose3D model"""
        try:
            if not os.path.exists(self.model_path):
                st.error(f"Model checkpoint not found at {self.model_path}")
                return False

            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)

            # Initialize model (adjust parameters based on your model)
            filter_widths = [3, 3, 3, 3, 3]  # Default architecture
            self.model = TemporalModel(
                17, 2, 17,  # 17 input joints, 2D coordinates, 17 output joints
                filter_widths=filter_widths,
                causal=False,
                dropout=0.25,
                channels=1024,
                dense=False
            )

            # Load model weights
            self.model.load_state_dict(checkpoint['model_pos'])
            self.model.to(self.device)
            self.model.eval()

            st.success("✅ Model loaded successfully!")
            return True

        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return False

    def extract_2d_keypoints(self, video_path):
        """Extract 2D keypoints from video using OpenPose or similar"""
        # This is a placeholder - in practice, you'd use a 2D pose detector
        # like OpenPose, Detectron2, or MediaPipe
        st.info("🔍 Extracting 2D keypoints... (This is a simulation)")

        cap = cv2.VideoCapture(video_path)
        keypoints_2d = []
        frame_count = 0

        progress_bar = st.progress(0)

        while cap.read()[0] and frame_count < max_frames:
            if frame_count % frame_skip == 0:
                # Simulate 2D keypoint extraction
                # In practice, replace this with actual 2D pose detection
                simulated_keypoints = self.simulate_2d_keypoints()
                keypoints_2d.append(simulated_keypoints)

            frame_count += 1
            progress_bar.progress(min(frame_count / max_frames, 1.0))

        cap.release()
        keypoints_2d = pad_keypoints(keypoints_2d, 243)

        return np.array(keypoints_2d)

    def simulate_2d_keypoints(self):
        """Simulate 2D keypoints for demonstration"""
        # This generates random but plausible 2D keypoints
        # Replace with actual 2D pose detection in production
        keypoints = np.random.rand(17, 2) * 1000  # 17 joints, x,y coordinates
        # Add some structure to make it look more like a person
        keypoints[0] = [500, 600]  # Hip center
        keypoints[7] = [500, 400]  # Spine
        keypoints[8] = [500, 300]  # Thorax
        keypoints[9] = [500, 200]  # Neck
        keypoints[10] = [500, 100]  # Head

        return keypoints

    def predict_3d_poses(self, keypoints_2d):
        # If your model class exposes it
        min_required_frames = self.model.receptive_field()

        if keypoints_2d.shape[0] < min_required_frames:
            st.error(
                f"Need at least {min_required_frames} frames, but got {keypoints_2d.shape[0]}")
            return None

        """Predict 3D poses from 2D keypoints"""
        if self.model is None:
            st.error("Model not loaded!")
            return None

        try:
            # Normalize keypoints (you may need to adjust this based on your preprocessing)
            keypoints_2d_norm = self.normalize_keypoints(keypoints_2d)

            # Prepare input tensor
            input_2d = torch.FloatTensor(
                keypoints_2d_norm).unsqueeze(0).to(self.device)

            # Predict 3D poses
            with torch.no_grad():
                predicted_3d = self.model(input_2d)

            # Convert to numpy and return
            poses_3d = predicted_3d.squeeze(0).cpu().numpy()
            return poses_3d

        except Exception as e:
            st.error(f"Error during 3D pose prediction: {str(e)}")
            return None

    def normalize_keypoints(self, keypoints_2d):
        """Normalize 2D keypoints for model input"""
        # Simple normalization - adjust based on your model's requirements
        keypoints_norm = keypoints_2d.copy()

        # Center around the root joint (hip)
        if len(keypoints_norm.shape) == 3:
            root_joint = keypoints_norm[:, 0:1, :]  # Hip joint
            keypoints_norm = keypoints_norm - root_joint

        # Scale normalization
        keypoints_norm = keypoints_norm / 1000.0

        return keypoints_norm


def create_3d_pose_plot(poses_3d, frame_idx=0):
    """Create a 3D plot of the pose"""
    if poses_3d is None or len(poses_3d) == 0:
        return None

    pose = poses_3d[frame_idx] if len(poses_3d.shape) > 2 else poses_3d

    # Create 3D scatter plot
    fig = go.Figure()

    # Add joints
    fig.add_trace(go.Scatter3d(
        x=pose[:, 0],
        y=pose[:, 1],
        z=pose[:, 2],
        mode='markers+text',
        marker=dict(size=8, color='red'),
        text=[f"{i}: {name}" for i, name in enumerate(JOINT_NAMES)],
        textposition="top center",
        name="Joints"
    ))

    # Add skeleton connections
    if show_skeleton:
        for connection in SKELETON_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(pose) and end_idx < len(pose):
                fig.add_trace(go.Scatter3d(
                    x=[pose[start_idx, 0], pose[end_idx, 0]],
                    y=[pose[start_idx, 1], pose[end_idx, 1]],
                    z=[pose[start_idx, 2], pose[end_idx, 2]],
                    mode='lines',
                    line=dict(color='blue', width=4),
                    showlegend=False
                ))

    # Update layout
    fig.update_layout(
        title=f"3D Pose - Frame {frame_idx + 1}",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="cube"
        ),
        width=800,
        height=600
    )

    return fig


def create_trajectory_plot(poses_3d):
    """Create a trajectory plot showing movement over time"""
    if poses_3d is None or len(poses_3d) == 0:
        return None

    # Extract hip position (root joint) trajectory
    hip_trajectory = poses_3d[:, 0, :]  # Hip is joint 0

    fig = go.Figure()

    # 3D trajectory
    fig.add_trace(go.Scatter3d(
        x=hip_trajectory[:, 0],
        y=hip_trajectory[:, 1],
        z=hip_trajectory[:, 2],
        mode='lines+markers',
        line=dict(color='green', width=4),
        marker=dict(size=4),
        name="Hip Trajectory"
    ))

    fig.update_layout(
        title="3D Trajectory (Hip Movement)",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="cube"
        ),
        width=800,
        height=600
    )

    return fig


def pad_keypoints(keypoints_2d, target_length):
    keypoints_2d = np.array(keypoints_2d)  # Ensure it's a NumPy array
    num_frames = keypoints_2d.shape[0]
    if num_frames >= target_length:
        return keypoints_2d
    padding = np.repeat(keypoints_2d[-1:],
                        target_length - num_frames, axis=0)
    return np.concatenate([keypoints_2d, padding], axis=0)


def main():
    # Check if VideoPose3D is available
    if not VIDEOPOSE3D_AVAILABLE:
        st.stop()

    # Initialize processor
    if 'processor' not in st.session_state:
        st.session_state.processor = None

    # Load model button
    if st.sidebar.button("Load Model"):
        with st.spinner("Loading VideoPose3D model..."):
            st.session_state.processor = VideoPose3DProcessor(model_path)

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file containing human movements"
    )

    if uploaded_file is not None and st.session_state.processor is not None:

        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        video_path = tfile.name

        st.video(uploaded_file)

        with st.spinner("Extracting 2D keypoints..."):
            keypoints_2d = st.session_state.processor.extract_2d_keypoints(
                video_path)

        with st.spinner("Predicting 3D poses..."):
            poses_3d = st.session_state.processor.predict_3d_poses(
                keypoints_2d)

        if poses_3d is not None:
            st.success("🎉 3D pose estimation complete!")

            # Display initial pose
            st.plotly_chart(create_3d_pose_plot(poses_3d, frame_idx=0))

            if show_trajectory:
                st.plotly_chart(create_trajectory_plot(poses_3d))

            # Optional: animation over time
            st.subheader("Pose Animation")
            frame_holder = st.empty()
            for frame_idx in range(0, len(poses_3d), frame_skip):
                fig = create_3d_pose_plot(poses_3d, frame_idx=frame_idx)
                frame_holder.plotly_chart(fig)
                time.sleep(animation_speed / 1000.0)

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_video_path = tmp_file.name

        # Display video info
        st.subheader("📹 Uploaded Video")
        col1, col2 = st.columns([2, 1])

        with col1:
            st.video(uploaded_file)

        with col2:
            st.info(f"**File:** {uploaded_file.name}")
            st.info(f"**Size:** {uploaded_file.size / (1024*1024):.2f} MB")

        # Process video button
        if st.button("🚀 Process Video", type="primary"):
            with st.spinner("Processing video..."):
                # Extract 2D keypoints
                st.subheader("🔍 2D Keypoint Extraction")
                keypoints_2d = st.session_state.processor.extract_2d_keypoints(
                    temp_video_path)

                if keypoints_2d is not None and len(keypoints_2d) > 0:
                    st.success(
                        f"✅ Extracted keypoints from {len(keypoints_2d)} frames")

                    # Predict 3D poses
                    st.subheader("🎯 3D Pose Estimation")
                    with st.spinner("Predicting 3D poses..."):
                        poses_3d = st.session_state.processor.predict_3d_poses(
                            keypoints_2d)

                    if poses_3d is not None:
                        st.success("✅ 3D pose estimation completed!")
                        print(f"3D poses shape: {poses_3d}")

                        # Store results in session state
                        st.session_state.poses_3d = poses_3d
                        st.session_state.keypoints_2d = keypoints_2d

                        # Display results
                        st.subheader("📊 Results")

                        # Create tabs for different visualizations
                        tab1, tab2, tab3 = st.tabs(
                            ["3D Pose Animation", "Trajectory", "Statistics"])

                        with tab1:
                            st.subheader("3D Pose Visualization")

                            # Frame selector
                            frame_idx = st.slider(
                                "Select Frame",
                                0, len(poses_3d) - 1, 0,
                                help="Navigate through frames to see pose changes"
                            )

                            # Create and display 3D pose plot
                            pose_fig = create_3d_pose_plot(poses_3d, frame_idx)
                            if pose_fig:
                                st.plotly_chart(
                                    pose_fig, use_container_width=True)

                            # Auto-play animation
                            if st.checkbox("Auto-play Animation"):
                                placeholder = st.empty()
                                for i in range(len(poses_3d)):
                                    with placeholder.container():
                                        pose_fig = create_3d_pose_plot(
                                            poses_3d, i)
                                        st.plotly_chart(
                                            pose_fig, use_container_width=True)
                                    time.sleep(animation_speed / 1000)

                        with tab2:
                            if show_trajectory:
                                st.subheader("Movement Trajectory")
                                traj_fig = create_trajectory_plot(poses_3d)
                                if traj_fig:
                                    st.plotly_chart(
                                        traj_fig, use_container_width=True)

                        with tab3:
                            st.subheader("Processing Statistics")
                            col1, col2, col3 = st.columns(3)

                            with col1:
                                st.metric("Frames Processed", len(poses_3d))

                            with col2:
                                st.metric(
                                    "Joints Detected", poses_3d.shape[1] if poses_3d is not None else 0)

                            with col3:
                                fps = len(poses_3d) / (len(poses_3d)
                                                       * frame_skip / 30)  # Approximate
                                st.metric("Processing FPS", f"{fps:.1f}")

                    else:
                        st.error("❌ Failed to estimate 3D poses")
                else:
                    st.error("❌ Failed to extract 2D keypoints")

        # Clean up temporary file
        try:
            os.unlink(temp_video_path)
        except:
            pass

    elif uploaded_file is not None and st.session_state.processor is None:
        st.warning(
            "⚠️ Please load the model first using the 'Load Model' button in the sidebar.")

    # Instructions
    if uploaded_file is None:
        st.subheader("📋 Instructions")
        st.markdown("""
        1. **Configure settings** in the sidebar (model path, processing options)
        2. **Load the model** by clicking 'Load Model' in the sidebar
        3. **Upload a video** using the file uploader above
        4. **Process the video** to see 3D pose estimation results
        
        ### Requirements:
        - Pre-trained VideoPose3D model checkpoint
        - Video file with human movements
        - Sufficient computational resources (GPU recommended)
        
        ### Features:
        - Real-time 3D pose visualization
        - Frame-by-frame navigation
        - Movement trajectory analysis
        - Animated pose sequences
        """)


if __name__ == "__main__":
    main()
