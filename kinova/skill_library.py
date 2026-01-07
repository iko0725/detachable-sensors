#!/usr/bin/env python3

import os
import sys
import rospy
import numpy as np
import time
from arm_client import ArmInterfaceClient
from command_interface import CartesianCommand, JointCommand, OpenGripperCommand, CloseGripperCommand, CartesianVelocityCommand, JointVelocityCommand
from grasp_apriltag_v2 import RosCameraApp, transfrom_cameraframe2robotbase
from cv_bridge import CvBridge
import apriltag
import cv2
from scipy.spatial.transform import Rotation as R


class AprilTagDetection:
    def __init__(self, marker_size=None, tag_family='tag36h11'):
        """
        Initialize AprilTag detector for robot transformation
        
        Args:
            marker_size: Size of the AprilTag in meters (default from manual_marker_size)
            tag_family: AprilTag family to detect ('tag36h11', 'tag25h9', 'tag16h5', etc.)
        """
        # Initialize ROS node
        # rospy.init_node('apriltag_robot_transform', anonymous=True)
        
        self.app = RosCameraApp(interactive_mode=False) 

        # CV Bridge for converting ROS images to OpenCV
        self.bridge = CvBridge()
        
        # AprilTag detector setup
        self.tag_family = tag_family
        options = apriltag.DetectorOptions(families=tag_family)
        self.detector = apriltag.Detector(options)
        rospy.loginfo(f"AprilTag detector initialized with family: {tag_family}")
        
        # Marker size in meters (can be set via ROS param or constructor arg)
        # Default: 3.9cm (0.039m) - adjust to match your actual marker size
        self.marker_size = marker_size if marker_size is not None else rospy.get_param("~marker_size", manual_marker_size)
        rospy.loginfo(f"AprilTag marker size set to {self.marker_size} meters")

        # Transformation setup
        self.T_ee_to_base = np.array([
            [5.12854183e-02, -9.98680944e-01, -2.48548240e-03, 0.36106130480766296],
            [-9.98683994e-01, -5.12859880e-02,  1.65962525e-04, 0.2441476434469223],
            [-2.93214032e-04,  2.47370004e-03, -9.99996897e-01, 0.5336148738861084],
            [0, 0, 0, 1]
        ])
        
        rospy.loginfo("AprilTag Robot Transform Node initialized")


    def get_camera_matrix(self):
        """Get camera matrix and distortion coefficients from camera info"""
        if self.app.caminfo_msg is None:
            return None, None
        
        K = self.app.caminfo_msg.K
        camera_matrix = np.array([
            [K[0], K[1], K[2]],
            [K[3], K[4], K[5]],
            [K[6], K[7], K[8]]
        ])
        
        dist_coeffs = np.array(self.app.caminfo_msg.D) if len(self.app.caminfo_msg.D) > 0 else np.zeros(5)
        return camera_matrix, dist_coeffs
    
    def detect_apriltag(self, estimate_pose=True):
        """Detect AprilTag markers in the image and return their centers and optionally poses
        
        Args:
            estimate_pose: If True, estimate 3D pose using known marker size (more accurate)
        
        Returns:
            all_detected_tags: List of dicts with marker info including 'pose' if estimate_pose=True
            image: Image with markers drawn
        """
        image = self.app.color.copy()
        depth = self.app.depth.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect AprilTag markers
        detections = self.detector.detect(gray)
        
        all_detected_tags = []
        
        print(f"Detected {len(detections)} AprilTag markers")
        
        if len(detections) > 0:
            # Estimate pose if requested and camera info is available
            camera_matrix, dist_coeffs = None, None
            if estimate_pose:
                camera_matrix, dist_coeffs = self.get_camera_matrix()
                if camera_matrix is None:
                    rospy.logwarn("Camera info not available, pose estimation disabled")
                    estimate_pose = False
            
            for detection in detections:
                # Get corners and center
                corners = detection.corners  # Shape: (4, 2)
                center_x = int(detection.center[0])
                center_y = int(detection.center[1])
                
                # Draw detected marker
                pts = corners.astype(int).reshape((-1, 1, 2))
                cv2.polylines(image, [pts], True, (0, 255, 0), 2)
                cv2.circle(image, (center_x, center_y), 5, (0, 255, 0), -1)
                
                # Add text with marker ID
                cv2.putText(
                    image, f"ID: {detection.tag_id}", 
                    (center_x + 10, center_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )
                
                marker_info = {
                    'id': detection.tag_id,
                    'center_px': (center_x, center_y),
                    'corners': corners
                }
                
                # Add pose information if available
                if estimate_pose and camera_matrix is not None:
                    try:
                        # Define 3D object points for the marker (in marker coordinate system)
                        # Marker is centered at origin, corners at +/- half_size
                        half_size = self.marker_size / 2.0
                        obj_points = np.array([
                            [-half_size, -half_size, 0],  # bottom-left
                            [half_size, -half_size, 0],   # bottom-right
                            [half_size, half_size, 0],     # top-right
                            [-half_size, half_size, 0]     # top-left
                        ], dtype=np.float32)
                        
                        # Use solvePnP to estimate pose
                        success, rvec, tvec = cv2.solvePnP(
                            obj_points, corners.astype(np.float32), 
                            camera_matrix, dist_coeffs,
                            flags=cv2.SOLVEPNP_ITERATIVE
                        )
                        
                        if success:
                            # tvec is the translation vector (marker center in camera frame)
                            # rvec is the rotation vector
                            tvec_flat = tvec.flatten()
                            rvec_flat = rvec.flatten()
                            marker_info['pose_camera'] = {
                                'translation': tvec_flat.tolist(),  # [x, y, z] in camera frame
                                'rotation_vec': rvec_flat.tolist(),  # rotation vector
                                'rotation_matrix': cv2.Rodrigues(rvec)[0].tolist()  # 3x3 rotation matrix
                            }
                            
                            # Draw pose axes for visualization
                            cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, 
                                            rvec, tvec, self.marker_size * 0.5)
                            
                            print(f"AprilTag ID {detection.tag_id} pose in camera frame: t={tvec_flat}, r={rvec_flat}")
                    except Exception as e:
                        rospy.logwarn(f"Pose estimation failed for tag {detection.tag_id}: {e}")
                
                all_detected_tags.append(marker_info)
                print(f"Detected AprilTag ID {detection.tag_id} at pixel ({center_x}, {center_y})")
        
        return all_detected_tags, image


class SkillLibrary:
    def __init__(self, arm_client):
        self.arm_client = arm_client

    def tighten_base(self):
        joint_velocity = np.array([0.0, 0, 0, 0, 0, 0.0, -0.1])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))
        time.sleep(6)
        joint_velocity = np.array([0,0,0,0,0,0,0])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))

    def loosen_base(self):
        joint_velocity = np.array([0.0, 0, 0, 0, 0, 0.0, 0.1])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))
        time.sleep(6)
        joint_velocity = np.array([0,0,0,0,0,0,0])
        self.arm_client.execute_command(JointVelocityCommand(joint_velocity))

    def picup_base(self, height_offset=0.1, manual_marker_size=0.039, surface_normal = None):
        node = AprilTagDetection(marker_size=manual_marker_size, tag_family='tag36h11')
        time.sleep(1)
        current_state = self.arm_client.get_state()['ee_pos']
        # Detect AprilTag markers with pose estimation (more accurate than depth-based)
        all_detected_tags, _ = node.detect_apriltag(estimate_pose=True)
        # Method: Use single marker corners (top-left and bottom-right)
        # AprilTag corner order: [0: bottom-left, 1: bottom-right, 2: top-right, 3: top-left]
        # We'll use corner 3 (top-left) and corner 1 (bottom-right) as p0 and p1
        marker_data = []  # List of dicts with position, orientation, and ID
        corner_points_in_base = []  # Will store two corner positions
        
        if len(all_detected_tags) > 0:
            # Use the first detected marker
            marker = all_detected_tags[0]
            
            # Calculate 3D positions for corners directly from marker pose
            # We don't need depth data - we have the full 3D pose from AprilTag detection!
            
            corner_3d_positions = []
            corner_names = ['top-left', 'bottom-right']
            
            if 'pose_camera' in marker:
                # Get marker pose in camera frame
                marker_center_cam = np.array(marker['pose_camera']['translation'])  # [x, y, z]
                R_marker_cam = np.array(marker['pose_camera']['rotation_matrix'])  # 3x3 rotation matrix
                
                # Define corner positions in marker's local coordinate system
                # Marker origin is at center, corners at +/- half_size
                half_size = node.marker_size / 2.0
                
                # Corner positions in marker frame
                # Corner order: [0: bottom-left, 1: bottom-right, 2: top-right, 3: top-left]
                corners_marker_frame = np.array([
                    [-half_size, -half_size, 0],  # 0: bottom-left
                    [half_size, -half_size, 0],   # 1: bottom-right
                    [half_size, half_size, 0],     # 2: top-right
                    [-half_size, half_size, 0]     # 3: top-left
                ])
                
                # Select top-left (index 3) and bottom-right (index 1)
                corner_indices = [3, 1]  # top-left, bottom-right
                
                for idx, corner_idx in enumerate(corner_indices):
                    # Transform corner from marker frame to camera frame
                    corner_marker = corners_marker_frame[corner_idx]
                    corner_cam = R_marker_cam @ corner_marker + marker_center_cam
                    
                    # Transform from camera frame to robot base frame
                    corner_cam_homo = np.append(corner_cam, 1)
                    robot_pt = transfrom_cameraframe2robotbase(corner_cam_homo, current_state[:3], current_state[3:])
                    
                    corner_points_in_base.append(robot_pt)
                    corner_3d_positions.append(robot_pt)
                    print(f"AprilTag ID {marker['id']} corner {corner_names[idx]} -> Camera 3D {corner_cam} -> Robot 3D {robot_pt}")
            else:
                print("Warning: No pose estimation available for marker, cannot calculate corner positions")
            
            # Get marker orientation if pose estimation was performed
            if 'pose_camera' in marker:
                # Marker rotation matrix in camera frame
                R_marker_cam = np.array(marker['pose_camera']['rotation_matrix'])
                
                # Transform marker orientation to robot base frame
                ee_rot = R.from_quat(current_state[3:]).as_matrix()
                ee_pos = np.array(current_state[:3])
                T_ee_to_base = np.eye(4)
                T_ee_to_base[:3, :3] = ee_rot
                T_ee_to_base[:3, 3] = ee_pos
                
                # Camera to EE transformation
                camera_rotation = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
                T_camera_to_ee = np.eye(4)
                T_camera_to_ee[:3, :3] = camera_rotation
                T_camera_to_ee[:3, 3] = np.array([0.024, 0.06, -0.132])
                
                T_camera_to_base = T_ee_to_base @ T_camera_to_ee
                R_camera_to_base = T_camera_to_base[:3, :3]
                
                # Marker orientation in base frame
                R_marker_base = R_camera_to_base @ R_marker_cam
                normal_base = R_marker_base[:, 2]  # z-axis of marker (normal to marker plane)
            else:
                normal_base = None
            
            # Store marker data for both corners
            if len(corner_3d_positions) == 2:
                marker_data = [
                    {
                        'id': marker['id'],
                        'corner': 'top-left',
                        'position': corner_3d_positions[0],
                        'normal_base': normal_base
                    },
                    {
                        'id': marker['id'],
                        'corner': 'bottom-right',
                        'position': corner_3d_positions[1],
                        'normal_base': normal_base
                    }
                ]
            
        # print(f"AprilTag corners in base frame: {len(corner_points_in_base)}")

        # Calculate gripper orientation from two corners of a single AprilTag marker
        # Assumptions:
        # 1. Top-left corner (p0) and bottom-right corner (p1) define gripper finger positions
        # 2. The corner-to-corner direction gives us one gripper axis (x or y)
        # 3. The gripper z-axis is perpendicular to the marker plane (pointing toward/away from marker)
        # 4. For Kinova Robotiq gripper: x-axis along finger opening, z-axis pointing down

        if surface_normal is not None: # manually set the surface normal to the world z-axis
            marker_data[0]['normal_base'] = surface_normal


        if len(corner_points_in_base) == 2 and len(marker_data) == 2:
            p0 = np.array(marker_data[0]['position'])  # First marker position [x, y, z]
            p1 = np.array(marker_data[1]['position'])  # Second marker position [x, y, z]
            
            # 3D direction vector from p0 to p1 (finger-to-finger direction)
            direction_3d = p1 - p0  # [dx, dy, dz]
            line_length = np.linalg.norm(direction_3d)
            
            # Check if line has valid length
            if line_length < 1e-6:
                print("Warning: Two points are too close together (distance < 1e-6)")
                line_orientation = None
            else:
                # Normalize to get unit direction vector
                direction_unit_3d = direction_3d / line_length
                
                # Determine gripper z-axis from marker normal
                # Use the marker normal (gripper z should be perpendicular to marker plane)
                avg_normal = marker_data[0]['normal_base'].copy()
                avg_normal = avg_normal / np.linalg.norm(avg_normal)
                
                # Project average normal onto plane perpendicular to finger direction
                z_gripper_proj = avg_normal - np.dot(avg_normal, direction_unit_3d) * direction_unit_3d
                z_gripper_norm = np.linalg.norm(z_gripper_proj)
                
                if z_gripper_norm > 1e-6:
                    z_gripper = z_gripper_proj / z_gripper_norm
                    # Ensure z points down (negative z component) for Robotiq gripper
                    if z_gripper[2] > 0:
                        z_gripper = -z_gripper
                else:
                    # Fallback: use world z-axis constraint
                    z_world = np.array([0.0, 0.0, -1.0])  # Pointing down
                    z_gripper_proj = z_world - np.dot(z_world, direction_unit_3d) * direction_unit_3d
                    z_gripper = z_gripper_proj / np.linalg.norm(z_gripper_proj)
                
                # For Kinova Robotiq gripper convention:
                # x-axis: along finger opening direction (finger-to-finger)
                # z-axis: pointing down (perpendicular to marker planes)
                # y-axis: completes right-handed frame
                x_gripper = direction_unit_3d  # Finger-to-finger direction
                y_gripper = np.cross(z_gripper, x_gripper)  # Complete right-handed frame
                y_gripper = y_gripper / np.linalg.norm(y_gripper)
                
                # Build rotation matrix (columns are x, y, z axes in base frame)
                rotation_matrix = np.column_stack([x_gripper, y_gripper, z_gripper])
                
                # Convert to quaternion
                rotation = R.from_matrix(rotation_matrix)
                quaternion = rotation.as_quat()  # Returns [x, y, z, w] format
                
                # Also calculate angles for reference
                # Projection onto x-y plane for yaw angle
                dx = direction_3d[0]
                dy = direction_3d[1]
                dz = direction_3d[2]
                yaw_rad = np.arctan2(dy, dx)  # Angle in x-y plane
                yaw_deg = np.degrees(yaw_rad)
                
                # Pitch angle (elevation from x-y plane)
                pitch_rad = np.arctan2(dz, np.sqrt(dx**2 + dy**2))
                pitch_deg = np.degrees(pitch_rad)
                
                # Get Euler angles from rotation
                euler_zyx = rotation.as_euler('zyx', degrees=False)  # [yaw, pitch, roll]
                
                # print("\n" + "="*60)
                # print("Gripper Orientation Analysis (from single AprilTag marker corners):")
                # print(f"  Corner 1 - Top-Left (Point 0): [{p0[0]:.4f}, {p0[1]:.4f}, {p0[2]:.4f}]")
                # print(f"  Corner 2 - Bottom-Right (Point 1): [{p1[0]:.4f}, {p1[1]:.4f}, {p1[2]:.4f}]")
                # print(f"  Finger-to-finger vector: [{dx:.4f}, {dy:.4f}, {dz:.4f}]")
                # print(f"  Gripper opening width: {line_length:.4f} m")
                # print(f"\n  Gripper Frame Axes (in base frame):")
                # print(f"    x-axis (finger-to-finger): [{x_gripper[0]:.4f}, {x_gripper[1]:.4f}, {x_gripper[2]:.4f}]")
                # print(f"    y-axis: [{y_gripper[0]:.4f}, {y_gripper[1]:.4f}, {y_gripper[2]:.4f}]")
                # print(f"    z-axis (pointing down): [{z_gripper[0]:.4f}, {z_gripper[1]:.4f}, {z_gripper[2]:.4f}]")
                
                # Show marker normal if available
                # if marker_data[0]['normal_base'] is not None:
                    # print(f"\n  Marker Normal (in base frame):")
                    # print(f"    Marker {marker_data[0]['id']} normal: [{marker_data[0]['normal_base'][0]:.4f}, {marker_data[0]['normal_base'][1]:.4f}, {marker_data[0]['normal_base'][2]:.4f}]")
                
                # print(f"\n  Angles:")
                # print(f"    Yaw (x-y plane): {yaw_rad:.4f} rad ({yaw_deg:.2f} degrees)")
                # print(f"    Pitch (elevation): {pitch_rad:.4f} rad ({pitch_deg:.2f} degrees)")
                # print(f"    Euler angles (zyx): yaw={euler_zyx[0]:.4f}, pitch={euler_zyx[1]:.4f}, roll={euler_zyx[2]:.4f}")
                # print(f"    Gripper Cartesian Orientation (Quaternion [x, y, z, w]):")
                # print(f"    Calculated: [{quaternion[0]:.6f}, {quaternion[1]:.6f}, {quaternion[2]:.6f}, {quaternion[3]:.6f}]")
                
                # Compare with ground truth
                ground_truth_quat = np.array(current_state[3:])
                ground_truth_quat_norm = ground_truth_quat / np.linalg.norm(ground_truth_quat)
                # print(f"    Ground Truth: [{ground_truth_quat_norm[0]:.6f}, {ground_truth_quat_norm[1]:.6f}, {ground_truth_quat_norm[2]:.6f}, {ground_truth_quat_norm[3]:.6f}]")
                
                # Calculate difference (accounting for quaternion double cover: q and -q are equivalent)
                diff1 = np.abs(quaternion - ground_truth_quat_norm)
                diff2 = np.abs(quaternion + ground_truth_quat_norm)  # Try negative quaternion
                min_diff = np.minimum(diff1, diff2)
                max_diff = np.max(min_diff)
                # print(f"    Max difference: {max_diff:.6f}")
                
                # Try different axis conventions to see which matches better
                # print(f"\n  Trying different axis conventions:")
                # print(f"    (x=finger means x-axis along finger opening, z=down means z-axis points down)")
                conventions_to_try = [
                    ("x=finger, z=down (current)", x_gripper, y_gripper, z_gripper),
                    ("x=finger, z=up", x_gripper, -y_gripper, -z_gripper),
                    ("-x=finger, z=down", -x_gripper, -y_gripper, z_gripper),
                    ("-x=finger, z=up", -x_gripper, y_gripper, -z_gripper),
                    ("y=finger, z=down", y_gripper, -x_gripper, z_gripper),
                    ("y=finger, z=up", y_gripper, x_gripper, -z_gripper),
                ]
                
                best_match_quat = quaternion
                best_match_diff = max_diff
                best_match_name = "x=finger, z=down (current)"
                
                for conv_name, x_ax, y_ax, z_ax in conventions_to_try:
                    try:
                        rot_mat = np.column_stack([x_ax, y_ax, z_ax])
                        rot = R.from_matrix(rot_mat)
                        quat = rot.as_quat()
                        diff1 = np.max(np.abs(quat - ground_truth_quat_norm))
                        diff2 = np.max(np.abs(quat + ground_truth_quat_norm))
                        conv_diff = min(diff1, diff2)
                        if conv_diff < best_match_diff:
                            best_match_diff = conv_diff
                            best_match_quat = quat
                            best_match_name = conv_name
                        # print(f"      {conv_name}: diff={conv_diff:.6f}")
                    except:
                        pass
                
                # print(f"    Best match: {best_match_name} (diff={best_match_diff:.6f})")
                
                # Use the best matching quaternion if it's significantly better
                if best_match_diff < max_diff - 0.01:  # If improvement is significant
                    quaternion = best_match_quat
                    print(f"    Using best match quaternion instead of initial calculation")
                
                # Calculate end effector position: 10 cm above the marker surfaces
                # Step 1: Calculate midpoint between the two markers
                midpoint = (p0 + p1) / 2.0
                
                # Step 2: Get the surface normal (from single marker normal, pointing away from surface)
                if marker_data[0]['normal_base'] is not None:
                    # Use the marker normal directly (both corners share the same marker)
                    surface_normal = marker_data[0]['normal_base'].copy()
                    surface_normal = surface_normal / np.linalg.norm(surface_normal)
                    
                    # Ensure normal points "up" (away from surface, positive z component typically)
                    # If normal points down, flip it
                    if surface_normal[2] < 0:
                        surface_normal = -surface_normal
                else:
                    # Fallback: use world z-axis (pointing up)
                    surface_normal = np.array([0.0, 0.0, 1.0])
                    rospy.logwarn("Marker normals not available, using world z-axis as surface normal")
                
                
                # Step 3: Move 10 cm (0.1 m) along the surface normal
                ee_position = midpoint + surface_normal * height_offset
                
                # print(f"\n  End Effector Position Calculation:")
                # print(f"    Midpoint between markers: [{midpoint[0]:.4f}, {midpoint[1]:.4f}, {midpoint[2]:.4f}]")
                # print(f"    Surface normal: [{surface_normal[0]:.4f}, {surface_normal[1]:.4f}, {surface_normal[2]:.4f}]")
                # print(f"    Height offset: {height_offset:.3f} m (10 cm)")
                print(f"    Calculated EE position: [{ee_position[0]:.4f}, {ee_position[1]:.4f}, {ee_position[2]:.4f}]")
                # print("="*60 + "\n")
                
                # Set end effector pose (position and orientation)
                self.arm_client.execute_command(CartesianCommand(ee_position, quaternion))
                # arm_interface.set_ee_pose(ee_position, quaternion) # quaternion is the best match quaternion
        else:
            print(f"Warning: Expected 2 corner points, got {len(corner_points_in_base)}")

    def place_base(self, position, orientation):
        self.arm_client.execute_command(CartesianCommand(position, orientation))

    def attach_sensor(self, height_offset=0.1, manual_marker_size=0.039, surface_normal = None):
        node = AprilTagDetection(marker_size=manual_marker_size, tag_family='tag36h11')
        time.sleep(1)
        current_state = self.arm_client.get_state()['ee_pos']
        # Detect AprilTag markers with pose estimation (more accurate than depth-based)
        all_detected_tags, _ = node.detect_apriltag(estimate_pose=True)
        # Method: Use single marker corners (top-left and bottom-right)
        # AprilTag corner order: [0: bottom-left, 1: bottom-right, 2: top-right, 3: top-left]
        # We'll use corner 3 (top-left) and corner 1 (bottom-right) as p0 and p1
        marker_data = []  # List of dicts with position, orientation, and ID
        corner_points_in_base = []  # Will store two corner positions
        
        if len(all_detected_tags) > 0:
            # Use the first detected marker
            marker = all_detected_tags[0]
            
            # Calculate 3D positions for corners directly from marker pose
            # We don't need depth data - we have the full 3D pose from AprilTag detection!
            
            corner_3d_positions = []
            corner_names = ['top-left', 'bottom-right']
            
            if 'pose_camera' in marker:
                # Get marker pose in camera frame
                marker_center_cam = np.array(marker['pose_camera']['translation'])  # [x, y, z]
                R_marker_cam = np.array(marker['pose_camera']['rotation_matrix'])  # 3x3 rotation matrix
                
                # Define corner positions in marker's local coordinate system
                # Marker origin is at center, corners at +/- half_size
                half_size = node.marker_size / 2.0
                
                # Corner positions in marker frame
                # Corner order: [0: bottom-left, 1: bottom-right, 2: top-right, 3: top-left]
                corners_marker_frame = np.array([
                    [-half_size, -half_size, 0],  # 0: bottom-left
                    [half_size, -half_size, 0],   # 1: bottom-right
                    [half_size, half_size, 0],     # 2: top-right
                    [-half_size, half_size, 0]     # 3: top-left
                ])
                
                # Select top-left (index 3) and bottom-right (index 1)
                corner_indices = [3, 1]  # top-left, bottom-right
                
                for idx, corner_idx in enumerate(corner_indices):
                    # Transform corner from marker frame to camera frame
                    corner_marker = corners_marker_frame[corner_idx]
                    corner_cam = R_marker_cam @ corner_marker + marker_center_cam
                    
                    # Transform from camera frame to robot base frame
                    corner_cam_homo = np.append(corner_cam, 1)
                    robot_pt = transfrom_cameraframe2robotbase(corner_cam_homo, current_state[:3], current_state[3:])
                    
                    corner_points_in_base.append(robot_pt)
                    corner_3d_positions.append(robot_pt)
                    print(f"AprilTag ID {marker['id']} corner {corner_names[idx]} -> Camera 3D {corner_cam} -> Robot 3D {robot_pt}")
            else:
                print("Warning: No pose estimation available for marker, cannot calculate corner positions")
            
            # Get marker orientation if pose estimation was performed
            if 'pose_camera' in marker:
                # Marker rotation matrix in camera frame
                R_marker_cam = np.array(marker['pose_camera']['rotation_matrix'])
                
                # Transform marker orientation to robot base frame
                ee_rot = R.from_quat(current_state[3:]).as_matrix()
                ee_pos = np.array(current_state[:3])
                T_ee_to_base = np.eye(4)
                T_ee_to_base[:3, :3] = ee_rot
                T_ee_to_base[:3, 3] = ee_pos
                
                # Camera to EE transformation
                camera_rotation = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
                T_camera_to_ee = np.eye(4)
                T_camera_to_ee[:3, :3] = camera_rotation
                T_camera_to_ee[:3, 3] = np.array([0.024, 0.06, -0.132])
                
                T_camera_to_base = T_ee_to_base @ T_camera_to_ee
                R_camera_to_base = T_camera_to_base[:3, :3]
                
                # Marker orientation in base frame
                R_marker_base = R_camera_to_base @ R_marker_cam
                normal_base = R_marker_base[:, 2]  # z-axis of marker (normal to marker plane)
            else:
                normal_base = None
            
            # Store marker data for both corners
            if len(corner_3d_positions) == 2:
                marker_data = [
                    {
                        'id': marker['id'],
                        'corner': 'top-left',
                        'position': corner_3d_positions[0],
                        'normal_base': normal_base
                    },
                    {
                        'id': marker['id'],
                        'corner': 'bottom-right',
                        'position': corner_3d_positions[1],
                        'normal_base': normal_base
                    }
                ]
            
        # print(f"AprilTag corners in base frame: {len(corner_points_in_base)}")

        # Calculate gripper orientation from two corners of a single AprilTag marker
        # Gripper orientation: PARALLEL to AprilTag surface, z-axis pointing from p0 to p1

        if surface_normal is not None: # manually set the surface normal to the world z-axis
            marker_data[0]['normal_base'] = surface_normal


        if len(corner_points_in_base) == 2 and len(marker_data) == 2:
            p0 = np.array(marker_data[0]['position'])  # First marker position [x, y, z]
            p1 = np.array(marker_data[1]['position'])  # Second marker position [x, y, z]
            
            # 3D direction vector from p0 to p1
            direction_3d = p1 - p0  # [dx, dy, dz]
            line_length = np.linalg.norm(direction_3d)
            
            # Check if line has valid length
            if line_length < 1e-6:
                print("Warning: Two points are too close together (distance < 1e-6)")
                line_orientation = None
            else:
                # Normalize to get unit direction vector
                direction_unit_3d = direction_3d / line_length
                
                # Gripper orientation: PARALLEL to AprilTag surface, pointing from p0 to p1
                # z-axis: gripper approach direction = from p0 to p1 (parallel to marker)
                # y-axis: marker normal (perpendicular to marker surface)
                # x-axis: completes right-handed frame (finger opening direction)
                
                z_gripper = direction_unit_3d  # Gripper points from p0 to p1
                
                # Get marker normal for y-axis (perpendicular to marker surface)
                marker_normal = marker_data[0]['normal_base'].copy()
                marker_normal = marker_normal / np.linalg.norm(marker_normal)
                
                # Project marker normal onto plane perpendicular to z_gripper to ensure orthogonality
                y_gripper_proj = marker_normal - np.dot(marker_normal, z_gripper) * z_gripper
                y_gripper_norm = np.linalg.norm(y_gripper_proj)
                
                if y_gripper_norm > 1e-6:
                    y_gripper = y_gripper_proj / y_gripper_norm
                else:
                    # Fallback: use world z-axis if marker normal is parallel to direction
                    z_world = np.array([0.0, 0.0, 1.0])
                    y_gripper_proj = z_world - np.dot(z_world, z_gripper) * z_gripper
                    y_gripper = y_gripper_proj / np.linalg.norm(y_gripper_proj)
                
                # x-axis: completes right-handed frame (finger opening direction)
                x_gripper = np.cross(y_gripper, z_gripper)
                x_gripper = x_gripper / np.linalg.norm(x_gripper)
                
                # Build rotation matrix (columns are x, y, z axes in base frame)
                rotation_matrix = np.column_stack([x_gripper, y_gripper, z_gripper])
                
                # Convert to quaternion
                rotation = R.from_matrix(rotation_matrix)
                quaternion = rotation.as_quat()  # Returns [x, y, z, w] format
                
                # Also calculate angles for reference
                # Projection onto x-y plane for yaw angle
                dx = direction_3d[0]
                dy = direction_3d[1]
                dz = direction_3d[2]
                yaw_rad = np.arctan2(dy, dx)  # Angle in x-y plane
                yaw_deg = np.degrees(yaw_rad)
                
                # Pitch angle (elevation from x-y plane)
                pitch_rad = np.arctan2(dz, np.sqrt(dx**2 + dy**2))
                pitch_deg = np.degrees(pitch_rad)
                
                # Get Euler angles from rotation
                euler_zyx = rotation.as_euler('zyx', degrees=False)  # [yaw, pitch, roll]

                # Calculate end effector position: 10 cm above the marker surfaces
                # Step 1: Calculate midpoint between the two markers
                midpoint = (p0 + p1) / 2.0
                
                # Step 2: Get the surface normal (from single marker normal, pointing away from surface)
                if marker_data[0]['normal_base'] is not None:
                    # Use the marker normal directly (both corners share the same marker)
                    surface_normal = marker_data[0]['normal_base'].copy()
                    surface_normal = surface_normal / np.linalg.norm(surface_normal)
                    
                    # Ensure normal points "up" (away from surface, positive z component typically)
                    # If normal points down, flip it
                    if surface_normal[2] < 0:
                        surface_normal = -surface_normal
                else:
                    # Fallback: use world z-axis (pointing up)
                    surface_normal = np.array([0.0, 0.0, 1.0])
                    rospy.logwarn("Marker normals not available, using world z-axis as surface normal")
                
                
                # Step 3: Move 10 cm (0.1 m) along the surface normal
                ee_position = midpoint + surface_normal * height_offset
                
                # print(f"\n  End Effector Position Calculation:")
                # print(f"    Midpoint between markers: [{midpoint[0]:.4f}, {midpoint[1]:.4f}, {midpoint[2]:.4f}]")
                # print(f"    Surface normal: [{surface_normal[0]:.4f}, {surface_normal[1]:.4f}, {surface_normal[2]:.4f}]")
                # print(f"    Height offset: {height_offset:.3f} m (10 cm)")
                print(f"    Calculated EE position: [{ee_position[0]:.4f}, {ee_position[1]:.4f}, {ee_position[2]:.4f}]")
                # print("="*60 + "\n")
                
                # Set end effector pose (position and orientation)
                self.arm_client.execute_command(CartesianCommand(ee_position, quaternion))
                # arm_interface.set_ee_pose(ee_position, quaternion) # quaternion is the best match quaternion
        else:
            print(f"Warning: Expected 2 corner points, got {len(corner_points_in_base)}")


if __name__ == '__main__':

    print("⏳ Initializing modified arm client...")
    
    # Register and connect
    arm_client = ArmInterfaceClient()
    skill_library = SkillLibrary(arm_client)
    # skill_library.picup_base(height_offset=0.1, surface_normal=np.array([0.0, 0.0, 1.0]))
    skill_library.attach_sensor(height_offset=0.1, manual_marker_size=0.039, surface_normal=np.array([0.0, 0.0, 1.0]))

    # joint_velocity = np.array([0.0, 0, 0, 0, 0, 0.0, -0.1])
    # arm_client.execute_command(JointVelocityCommand(joint_velocity))

    # time.sleep(8)

    # joint_velocity = np.array([0,0,0,0,0,0,0])
    # arm_client.execute_command(JointVelocityCommand(joint_velocity))