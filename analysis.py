def analyze_exercise(poses_3d, exercise_type, fps):
    results = {"reps": 0, "feedback": []}

    if exercise_type == "Squat":
        analyze_squat(poses_3d, results, fps)
    elif exercise_type == "Push-up":
        analyze_squat(poses_3d, results, fps)
    # Add more exercises as needed

    return results


def analyze_squat(poses_3d, results, fps):
    # Implement squat-specific analysis
    knee_angle_threshold = 100  # degrees
    hip_angle_threshold = 120   # degrees
    rep_count = 0
    in_rep = False

    for pose in poses_3d:
        # Calculate joint angles (knee and hip)
        knee_angle = calculate_angle(
            pose[25], pose[23], pose[21])  # Example calculation
        hip_angle = calculate_angle(pose[23], pose[11], pose[13])

        # Rep counting logic
        if not in_rep and knee_angle < knee_angle_threshold:
            in_rep = True
        elif in_rep and knee_angle > knee_angle_threshold:
            rep_count += 1
            in_rep = False

        # Form feedback
        if hip_angle < 160:
            results["feedback"].append("Keep your back straighter")
        if knee_angle < 90:
            results["feedback"].append("Ensure proper knee bend")

    results["reps"] = rep_count


def calculate_angle(a, b, c):
    # Calculate angle between three points
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
        np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)

    return angle
