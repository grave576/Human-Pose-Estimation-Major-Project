# app.py
import streamlit as st
from extract_2d_keypoints import extract_2d_keypoints
from extract_2d_keypoints import mediapipe_to_h36m
from predict_3d import load_model, predict_3d_poses
from rep_counter import count_reps_from_3d_pose, calculate_angle
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
from output_video import draw_keypoints_on_video
import os
import matplotlib.pyplot as plt

# Human3.6M skeleton connections (bone pairs)
# Human3.6M CONNECTIONS for 17 keypoints
H36M_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3),        # Right leg
    (0, 4), (4, 5), (5, 6),        # Left leg
    (0, 7), (7, 8), (8, 9), (9, 10),  # Spine to head
    (8, 14), (14, 15), (15, 16),      # Right arm (shoulder to wrist)
    (8, 11), (11, 12), (12, 13)       # Left arm (shoulder to wrist)
]

# Human3.6M joint names for reference
H36M_JOINT_NAMES = [
    'Hip',           # 0
    'RightHip',      # 1
    'RightKnee',     # 2
    'RightAnkle',    # 3
    'LeftHip',       # 4
    'LeftKnee',      # 5
    'LeftAnkle',     # 6
    'Spine',         # 7
    'Thorax',        # 8
    'Neck/Nose',     # 9
    'Head',          # 10
    'LeftShoulder',  # 11
    'LeftElbow',     # 12
    'LeftWrist',     # 13
    'RightShoulder',  # 14
    'RightElbow',    # 15
    'RightWrist'     # 16
]


def normalize_keypoints_2d(kpts):
    """Normalize keypoints per frame"""
    if isinstance(kpts, np.ndarray):
        if kpts.ndim == 3:  # (T, J, 2)
            mean = np.mean(kpts, axis=1, keepdims=True)  # (T, 1, 2)
            std = np.std(kpts, axis=1, keepdims=True)
            kpts = (kpts - mean) / (std + 1e-8)
        elif kpts.ndim == 4:  # (B, T, J, 2)
            mean = np.mean(kpts, axis=2, keepdims=True)  # (B, T, 1, 2)
            std = np.std(kpts, axis=2, keepdims=True)
            kpts = (kpts - mean) / (std + 1e-8)
    return kpts


def create_3d_skeleton_plot(pose_3d, frame_idx=0, title="Human3.6M 3D Pose"):
    """Create a 3D skeleton plot for a single frame using Human3.6M connections"""

    # Convert to numpy if it's a tensor
    if isinstance(pose_3d, torch.Tensor):
        pose_3d = pose_3d.detach().cpu().numpy()

    # Handle different input shapes
    if pose_3d.ndim == 4:  # (batch, time, joints, 3)
        pose_frame = pose_3d[0, frame_idx]
    elif pose_3d.ndim == 3:  # (time, joints, 3)
        pose_frame = pose_3d[frame_idx]
    else:
        pose_frame = pose_3d

    # Validate frame index
    if pose_3d.ndim >= 3:
        max_frames = pose_3d.shape[1] if pose_3d.ndim == 4 else pose_3d.shape[0]
        if frame_idx >= max_frames:
            frame_idx = max_frames - 1
            st.warning(f"Frame index adjusted to {frame_idx}")

    # Extract coordinates
    x = pose_frame[:, 0]
    y = pose_frame[:, 1]
    z = pose_frame[:, 2]

    # Create the plot
    fig = go.Figure()

    # Add skeleton connections
    for connection in H36M_CONNECTIONS:
        joint1, joint2 = connection
        if joint1 < len(pose_frame) and joint2 < len(pose_frame):
            fig.add_trace(go.Scatter3d(
                x=[x[joint1], x[joint2]],
                y=[y[joint1], y[joint2]],
                z=[z[joint1], z[joint2]],
                mode='lines',
                line=dict(color='blue', width=4),
                showlegend=False,
                hoverinfo='skip'
            ))

    # Add joint points with labels
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(
            size=8,
            color='red',
            symbol='circle'
        ),
        text=[f'{i}: {H36M_JOINT_NAMES[i]}' for i in range(len(x))],
        hovertemplate='<b>%{text}</b><br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>',
        showlegend=False
    ))

    # Update layout
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.2, y=1.2, z=1.2)
            )
        ),
        width=800,
        height=600
    )

    return fig


def create_angle_timeline(pose_3d_seq, joint_indices=None, angle_threshold_down=110,
                          angle_threshold_up=160):
    """Create a timeline showing knee angle changes with improved error handling"""

    # Convert torch tensor to numpy if needed
    if isinstance(pose_3d_seq, torch.Tensor):
        pose_3d_seq = pose_3d_seq.detach().cpu().numpy()

    # Handle different input shapes
    if pose_3d_seq.ndim == 4:
        pose_3d_seq = pose_3d_seq[0]
    elif pose_3d_seq.ndim != 3:
        st.error(f"Expected 3D or 4D input, got shape: {pose_3d_seq.shape}")
        return None

    st.write(f"Processing pose sequence with shape: {pose_3d_seq.shape}")

    # Default joint indices to try (multiple combinations for H36M format)
    if joint_indices is None:
        joint_combinations = [
            (1, 2, 3),    # Right: Hip, Knee, Ankle (most common for H36M)
            (4, 5, 6),    # Left: Hip, Knee, Ankle
            (0, 1, 2),    # Alternative: starting from root
        ]
    else:
        joint_combinations = [joint_indices]

    angles = []
    frames = []
    successful_joints = None

    # Try different joint index combinations
    for joint_combo in joint_combinations:
        hip_idx, knee_idx, ankle_idx = joint_combo

        # Check if indices are valid for this pose sequence
        max_idx = max(hip_idx, knee_idx, ankle_idx)
        if max_idx >= pose_3d_seq.shape[1]:
            st.write(
                f"Skipping joint combination {joint_combo} - max index {max_idx} >= {pose_3d_seq.shape[1]}")
            continue

        st.write(
            f"Trying joint combination: {H36M_JOINT_NAMES[hip_idx]} -> {H36M_JOINT_NAMES[knee_idx]} -> {H36M_JOINT_NAMES[ankle_idx]}")

        temp_angles = []
        temp_frames = []
        valid_frames = 0

        for frame_idx, frame in enumerate(pose_3d_seq):
            try:
                hip = frame[hip_idx]
                knee = frame[knee_idx]
                ankle = frame[ankle_idx]

                # Validate that we have 3D coordinates
                if len(hip) != 3 or len(knee) != 3 or len(ankle) != 3:
                    continue

                # Calculate angle
                angle = calculate_angle(hip, knee, ankle)

                # Check for reasonable angle values (0-180 degrees)
                if 0 <= angle <= 180:
                    temp_angles.append(angle)
                    temp_frames.append(frame_idx)
                    valid_frames += 1

            except (IndexError, ValueError) as e:
                continue

        st.write(
            f"Joint combination {joint_combo}: {valid_frames} valid frames out of {len(pose_3d_seq)}")

        # Use this combination if we got enough valid frames
        if valid_frames > len(pose_3d_seq) * 0.5:  # At least 50% valid frames
            angles = temp_angles
            frames = temp_frames
            successful_joints = joint_combo
            st.success(
                f"Using joint combination: {[H36M_JOINT_NAMES[i] for i in joint_combo]}")
            break

    if not angles:
        st.error("Could not extract angles from any joint combination!")
        st.write("Available joint indices:", list(range(pose_3d_seq.shape[1])))
        return None

    st.write(f"Successfully extracted {len(angles)} angle measurements")
    st.write(f"Angle range: {min(angles):.1f}° to {max(angles):.1f}°")

    # Create the plot
    fig = go.Figure()

    # Main angle line
    fig.add_trace(go.Scatter(
        x=frames,
        y=angles,
        mode='lines+markers',
        name=f'Knee Angle ({H36M_JOINT_NAMES[successful_joints[1]]})',
        line=dict(color='green', width=2),
        marker=dict(size=4),
        hovertemplate='Frame: %{x}<br>Angle: %{y:.1f}°<extra></extra>'
    ))

    # Add threshold lines
    fig.add_hline(y=angle_threshold_down, line_dash="dash", line_color="red",
                  annotation_text=f"Down Threshold ({angle_threshold_down}°)",
                  annotation_position="top right")
    fig.add_hline(y=angle_threshold_up, line_dash="dash", line_color="blue",
                  annotation_text=f"Up Threshold ({angle_threshold_up}°)",
                  annotation_position="bottom right")

    # Add rep detection zones
    fig.add_hrect(y0=0, y1=angle_threshold_down,
                  fillcolor="red", opacity=0.1,
                  annotation_text="Rep Down Zone", annotation_position="inside top left")
    fig.add_hrect(y0=angle_threshold_up, y1=180,
                  fillcolor="blue", opacity=0.1,
                  annotation_text="Rep Up Zone", annotation_position="inside bottom left")

    # Update layout
    fig.update_layout(
        title=f"Knee Angle Over Time<br><sub>Joints: {' -> '.join([H36M_JOINT_NAMES[i] for i in successful_joints])}</sub>",
        xaxis_title="Frame Number",
        yaxis_title="Angle (degrees)",
        width=900,
        height=500,
        showlegend=True,
        hovermode='x unified'
    )

    # Set y-axis range for better visualization
    plt.ylim(max(0, min(angles) - 10), min(180, max(angles) + 10))

    return fig


def debug_pose_structure(pose_3d_seq):
    """Debug function to understand the structure of your pose sequence"""
    if isinstance(pose_3d_seq, torch.Tensor):
        pose_3d_seq = pose_3d_seq.detach().cpu().numpy()

    if pose_3d_seq.ndim == 4:
        pose_3d_seq = pose_3d_seq[0]

    with st.expander("🔍 Pose Structure Debug Info"):
        st.write("**Shape:**", pose_3d_seq.shape)
        st.write("**Data type:**", pose_3d_seq.dtype)
        st.write("**Number of frames:**", pose_3d_seq.shape[0])
        st.write("**Number of joints:**", pose_3d_seq.shape[1])
        st.write("**Coordinates per joint:**", pose_3d_seq.shape[2])

        # Show first frame joint positions
        st.write("**First frame joint positions:**")
        joint_data = []
        for i in range(min(17, pose_3d_seq.shape[1])):  # Show first 17 joints
            joint_pos = pose_3d_seq[0, i]
            joint_name = H36M_JOINT_NAMES[i] if i < len(
                H36M_JOINT_NAMES) else f"Joint {i}"
            joint_data.append({
                "Joint": i,
                "Name": joint_name,
                "X": f"{joint_pos[0]:.3f}",
                "Y": f"{joint_pos[1]:.3f}",
                "Z": f"{joint_pos[2]:.3f}"
            })

        st.dataframe(joint_data)

        # Show some statistics
        st.write("**Value ranges:**")
        st.write(
            f"- X: {pose_3d_seq[:, :, 0].min():.2f} to {pose_3d_seq[:, :, 0].max():.2f}")
        st.write(
            f"- Y: {pose_3d_seq[:, :, 1].min():.2f} to {pose_3d_seq[:, :, 1].max():.2f}")
        st.write(
            f"- Z: {pose_3d_seq[:, :, 2].min():.2f} to {pose_3d_seq[:, :, 2].max():.2f}")


# Streamlit App
st.set_page_config(
    page_title="Exercise Rep Counter",
    page_icon="🏋️",
    layout="wide"
)

st.title("🏋️ Exercise Repetition Counter with 3D Pose Estimation")
st.markdown(
    "Upload your workout video to automatically count repetitions using AI-powered 3D pose estimation!")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    angle_threshold_down = st.slider("Down Threshold (°)", 90, 130, 110,
                                     help="Angle threshold for bent position")
    angle_threshold_up = st.slider("Up Threshold (°)", 140, 180, 160,
                                   help="Angle threshold for extended position")

    st.subheader("🦴 Joint Selection")
    exercise_type = st.selectbox(
        "Exercise Type",
        ["Right Leg (Squats/Lunges)", "Left Leg", "Right Arm", "Left Arm"],
        help="Select which limb to analyze"
    )

    # Set joint indices based on exercise type
    if exercise_type == "Right Leg (Squats/Lunges)":
        joint_indices = (1, 2, 3)  # Right Hip, Knee, Ankle
    elif exercise_type == "Left Leg":
        joint_indices = (4, 5, 6)  # Left Hip, Knee, Ankle
    elif exercise_type == "Right Arm":
        joint_indices = (14, 15, 16)  # Right Shoulder, Elbow, Wrist
    else:  # Left Arm
        joint_indices = (11, 12, 13)  # Left Shoulder, Elbow, Wrist

# Main content
video_file = st.file_uploader(
    "Upload your workout video",
    type=["mp4", "mov", "avi"],
    help="Supported formats: MP4, MOV, AVI"
)

if video_file is not None:
    # Create columns for better layout
    col1, col2 = st.columns([2, 1])

    with col1:
        st.video(video_file)

    with col2:
        st.info("📋 **Processing Steps:**\n"
                "1. Extract 2D keypoints\n"
                "2. Convert to H36M format\n"
                "3. Predict 3D poses\n"
                "4. Analyze joint angles\n"
                "5. Count repetitions")

    # Save uploaded file
    with open("temp_video.mp4", "wb") as f:
        f.write(video_file.read())

    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        # Step 1: Extract keypoints
        status_text.text("🔍 Extracting 2D keypoints...")
        progress_bar.progress(20)

        kpts_2d = extract_2d_keypoints("temp_video.mp4")

        # Step 2: Convert format
        status_text.text("🔄 Converting to H36M format...")
        progress_bar.progress(40)

        # Shape fix: support (T, 33, 2) or (1, T, 33, 2)
        if kpts_2d.ndim == 3 and kpts_2d.shape[1] == 33:
            kpts_coco = mediapipe_to_h36m(kpts_2d)
        elif kpts_2d.ndim == 4 and kpts_2d.shape[2] == 33:
            kpts_coco = mediapipe_to_h36m(kpts_2d)
        else:
            st.error(f"Unexpected keypoint shape: {kpts_2d.shape}")
            st.stop()

        kpts_coco = normalize_keypoints_2d(kpts_coco)
        st.success("✅ 2D keypoints extracted and normalized!")

        # Step 3: Create keypoint overlay video
        status_text.text("🎥 Creating keypoint overlay video...")
        progress_bar.progress(60)

        try:
            draw_keypoints_on_video(
                "temp_video.mp4", kpts_coco, "output_keypoints.mp4")
            st.success("✅ Keypoints overlay video generated!")

            # Display the overlay video
            if os.path.exists("output_keypoints.mp4"):
                with open("output_keypoints.mp4", "rb") as f:
                    st.video(f.read())
        except Exception as e:
            st.warning(f"Could not create overlay video: {str(e)}")

        # Step 4: Load 3D model and predict
        status_text.text("📡 Loading 3D pose estimation model...")
        progress_bar.progress(70)

        model = load_model("checkpoint/pretrained_h36m_cpn.bin")

        status_text.text("🎯 Predicting 3D poses...")
        progress_bar.progress(80)

        # Ensure correct shape
        if kpts_coco.ndim == 3:
            kpts_coco = np.expand_dims(kpts_coco, axis=0)
        elif kpts_coco.ndim != 4:
            st.error("Keypoints must be (T, 17, 2) or (1, T, 17, 2)")
            st.stop()

        # Final shape check
        if kpts_coco.shape[-2:] != (17, 2):
            st.error(f"Expected shape (1, T, 17, 2), got {kpts_coco.shape}")
            st.stop()

        pose3d = predict_3d_poses(model, kpts_coco)

        status_text.text("🔁 Counting repetitions...")
        progress_bar.progress(90)

        # Step 5: Count reps
        reps = count_reps_from_3d_pose(
            pose3d,
            angle_threshold_down=angle_threshold_down,
            angle_threshold_up=angle_threshold_up,
            joint_indices=joint_indices
        )

        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")

    except Exception as e:
        st.error(f"Error during processing: {str(e)}")
        st.stop()

    # Results Section
    st.markdown("---")
    st.header("📊 Results")

    # Get sequence info
    if isinstance(pose3d, torch.Tensor):
        seq_len = pose3d.shape[1] if pose3d.ndim == 4 else pose3d.shape[0]
    else:
        seq_len = pose3d.shape[1] if pose3d.ndim == 4 else pose3d.shape[0]

    # Display metrics prominently
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🏆 Total Reps", reps)
    with col2:
        st.metric("📹 Total Frames", seq_len)
    with col3:
        duration_est = seq_len / 30  # Assuming 30 FPS
        st.metric("⏱️ Duration (est)", f"{duration_est:.1f}s")
    with col4:
        reps_per_min = (reps / duration_est) * 60 if duration_est > 0 else 0
        st.metric("📈 Reps/Min", f"{reps_per_min:.1f}")

    # 3D Visualization Section
    st.subheader("🦴 3D Pose Visualization")

    # Debug info (collapsible)
    debug_pose_structure(pose3d)

    # Frame selector
    col1, col2 = st.columns([1, 3])

    with col1:
        frame_idx = st.slider(
            "Select Frame",
            min_value=0,
            max_value=max(0, seq_len - 1),
            value=seq_len // 2,
            help="Slide to see different frames of the 3D pose"
        )

        st.write(f"**Frame {frame_idx + 1} of {seq_len}**")

        # Display current joint info
        if isinstance(pose3d, torch.Tensor):
            pose_np = pose3d.detach().cpu().numpy()
        else:
            pose_np = pose3d

        if pose_np.ndim == 4:
            current_pose = pose_np[0, frame_idx]
        else:
            current_pose = pose_np[frame_idx]

        # Show selected joints for current analysis
        hip_idx, knee_idx, ankle_idx = joint_indices
        if all(idx < len(current_pose) for idx in joint_indices):
            current_angle = calculate_angle(
                current_pose[hip_idx],
                current_pose[knee_idx],
                current_pose[ankle_idx]
            )
            st.metric("🔢 Current Angle", f"{current_angle:.1f}°")

            # Show joint positions
            st.write("**Selected Joints:**")
            st.write(f"- {H36M_JOINT_NAMES[hip_idx]}: {current_pose[hip_idx]}")
            st.write(
                f"- {H36M_JOINT_NAMES[knee_idx]}: {current_pose[knee_idx]}")
            st.write(
                f"- {H36M_JOINT_NAMES[ankle_idx]}: {current_pose[ankle_idx]}")

    with col2:
        # Create and display 3D skeleton
        fig_3d = create_3d_skeleton_plot(
            pose3d, frame_idx, f"3D Skeleton - Frame {frame_idx + 1}")
        st.plotly_chart(fig_3d, use_container_width=True)

    # Joint Angle Analysis
    st.subheader("📈 Joint Angle Analysis")
    angle_fig = create_angle_timeline(
        pose3d,
        joint_indices=joint_indices,
        angle_threshold_down=angle_threshold_down,
        angle_threshold_up=angle_threshold_up
    )

    if angle_fig:
        st.plotly_chart(angle_fig, use_container_width=True)
    else:
        st.warning("Could not generate angle timeline - check joint indices")

    # Final success message
    st.success(
        f"🎉 Analysis Complete! Found **{reps} repetitions** in {seq_len} frames using {exercise_type.lower()} analysis.")

    # Cleanup
    try:
        os.remove("temp_video.mp4")
        if os.path.exists("output_keypoints.mp4"):
            os.remove("output_keypoints.mp4")
    except:
        pass

else:
    st.info("👆 Please upload a workout video to get started!")

    # Show example/instructions
    with st.expander("📖 How to use this app"):
        st.markdown("""
        **Steps to analyze your workout:**
        1. **Upload a video** of your exercise (squats, lunges, etc.)
        2. **Adjust settings** in the sidebar if needed
        3. **Wait for processing** - this may take a few minutes
        4. **View results** including 3D pose visualization and rep count
        
        **Tips for best results:**
        - Ensure good lighting and clear view of the person
        - Person should be clearly visible throughout the exercise
        - Avoid background clutter
        - Camera should be relatively stable
        
        **Supported exercises:**
        - Squats, lunges (leg exercises)
        - Push-ups, pull-ups (arm exercises) 
        - Any repetitive movement with clear joint angles
        """)
