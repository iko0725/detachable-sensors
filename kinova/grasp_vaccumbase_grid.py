#!/usr/bin/env python3

import os
import sys
import rospy
import cv2
import numpy as np
import json, time
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped

sys.path.append('/home/rss/grooming_ws/combing')
sys.path.append('/home/isacc/grooming_ws')
from camera_to_robot_transform import CameraToRobotTransformer
import numpy as np
from scipy.spatial.transform import Rotation as R

import os
import threading
from datetime import datetime

import numpy as np

import rospy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import message_filters

# Optional, but handy for robust projection math
try:
    from image_geometry import PinholeCameraModel
    HAS_IG = True
except Exception:
    HAS_IG = False
from arm_interface import ArmInterface, ArmManager, NUC_HOSTNAME, ARM_RPC_PORT, RPC_AUTHKEY


# ============================================================================
# CONFIGURATION: Define your 9-marker grid layout here
# ============================================================================
manual_marker_size = 0.02  # Size of each individual marker in meters

# Define the 3D positions of all 9 markers in the GRIPPER FRAME
# Assumes markers are arranged in a 3x3 grid on a planar surface
# Adjust these coordinates to match your actual physical setup!
# Format: {marker_id: [x, y, z] in gripper frame (meters)}

# OPTION 1: 3x3 Grid Layout
# Grid layout (looking at the gripper):
#   0   1   2
#   3   4   5
#   6   7   8
MARKER_SPACING = 0.06  # 6cm between marker centers
GRIPPER_MARKER_POSITIONS_3X3 = {
    0: [-MARKER_SPACING, -MARKER_SPACING, 0.0],   # Top-left
    1: [0.0, -MARKER_SPACING, 0.0],               # Top-center
    2: [MARKER_SPACING, -MARKER_SPACING, 0.0],    # Top-right
    3: [-MARKER_SPACING, 0.0, 0.0],               # Middle-left
    4: [0.0, 0.0, 0.0],                           # Center
    5: [MARKER_SPACING, 0.0, 0.0],                # Middle-right
    6: [-MARKER_SPACING, MARKER_SPACING, 0.0],    # Bottom-left
    7: [0.0, MARKER_SPACING, 0.0],                # Bottom-center
    8: [MARKER_SPACING, MARKER_SPACING, 0.0],     # Bottom-right
}

# OPTION 2: Circle Layout
# Markers arranged in a circle around center (marker 4)
# Useful if you have limited space or want uniform coverage
RADIUS = 0.04  # 4cm radius circle
GRIPPER_MARKER_POSITIONS_CIRCLE = {
    4: [0.0, 0.0, 0.0],  # Center marker
    # 8 markers evenly spaced around the circle
    0: [RADIUS * np.cos(0 * np.pi/4), RADIUS * np.sin(0 * np.pi/4), 0.0],      # 0°
    1: [RADIUS * np.cos(1 * np.pi/4), RADIUS * np.sin(1 * np.pi/4), 0.0],      # 45°
    2: [RADIUS * np.cos(2 * np.pi/4), RADIUS * np.sin(2 * np.pi/4), 0.0],      # 90°
    3: [RADIUS * np.cos(3 * np.pi/4), RADIUS * np.sin(3 * np.pi/4), 0.0],      # 135°
    5: [RADIUS * np.cos(4 * np.pi/4), RADIUS * np.sin(4 * np.pi/4), 0.0],      # 180°
    6: [RADIUS * np.cos(5 * np.pi/4), RADIUS * np.sin(5 * np.pi/4), 0.0],      # 225°
    7: [RADIUS * np.cos(6 * np.pi/4), RADIUS * np.sin(6 * np.pi/4), 0.0],      # 270°
    8: [RADIUS * np.cos(7 * np.pi/4), RADIUS * np.sin(7 * np.pi/4), 0.0],      # 315°
}

# OPTION 3: Compact / Random / Irregular Layout
# Whatever arrangement fits your gripper! Just measure the positions.
GRIPPER_MARKER_POSITIONS_CUSTOM = {
    0: [-0.05, -0.02, 0.0],   # Wherever marker 0 actually is
    1: [0.03, -0.025, 0.0],   # Wherever marker 1 actually is
    2: [0.04, 0.01, 0.0],     # ... and so on
    3: [-0.03, 0.015, 0.0],
    4: [0.0, 0.0, 0.0],
    5: [0.02, 0.03, 0.0],
    6: [-0.04, 0.04, 0.0],
    7: [0.01, -0.04, 0.0],
    8: [0.05, 0.02, 0.0],
}

# OPTION 4: Two-Finger Layout
# One row on each gripper finger - good for parallel jaw grippers
GRIPPER_MARKER_POSITIONS_2_FINGERS = {
    # Left finger (5 markers in a line)
    0: [-0.04, -MARKER_SPACING*2, 0.0],
    1: [-0.04, -MARKER_SPACING, 0.0],
    2: [-0.04, 0.0, 0.0],
    3: [-0.04, MARKER_SPACING, 0.0],
    4: [-0.04, MARKER_SPACING*2, 0.0],
    # Right finger (4 markers in a line)
    5: [0.04, -MARKER_SPACING*1.5, 0.0],
    6: [0.04, -MARKER_SPACING*0.5, 0.0],
    7: [0.04, MARKER_SPACING*0.5, 0.0],
    8: [0.04, MARKER_SPACING*1.5, 0.0],
}

# ============================================================================
# SELECT YOUR LAYOUT: Uncomment the one you're using
# ============================================================================
GRIPPER_MARKER_POSITIONS = GRIPPER_MARKER_POSITIONS_3X3        # 3x3 grid
# GRIPPER_MARKER_POSITIONS = GRIPPER_MARKER_POSITIONS_CIRCLE    # Circle pattern
# GRIPPER_MARKER_POSITIONS = GRIPPER_MARKER_POSITIONS_CUSTOM    # Custom/irregular
# GRIPPER_MARKER_POSITIONS = GRIPPER_MARKER_POSITIONS_2_FINGERS # Two fingers

# ⚠️ IMPORTANT: Use calibration mode to get accurate positions!
# Run: python3 grasp_vaccumbase_grid.py --calibrate
# This will measure your actual marker positions automatically.


def transform_slam2robotframe(trans_array, current_cartesian_pos, current_cartesian_ori):
    """Transform from camera frame to robot base frame"""
    rotation_matrix = R.from_quat(current_cartesian_ori).as_matrix()
    ee_position = np.array(current_cartesian_pos)

    T_ee_to_base = np.array([
        [rotation_matrix[0][0], rotation_matrix[0][1], rotation_matrix[0][2], ee_position[0]],
        [rotation_matrix[1][0], rotation_matrix[1][1], rotation_matrix[1][2], ee_position[1]],
        [rotation_matrix[2][0], rotation_matrix[2][1], rotation_matrix[2][2], ee_position[2]],
        [0, 0, 0, 1]
    ])
    camera_rotation = np.array([
                [-1, 0, 0],
                [0, -1, 0],
                [0, 0, 1]
            ])
    T_camera_to_ee = np.array([
        [camera_rotation[0][0], camera_rotation[0][1], camera_rotation[0][2], 0.024],
        [camera_rotation[1][0], camera_rotation[1][1], camera_rotation[1][2], 0.06],
        [camera_rotation[2][0], camera_rotation[2][1], camera_rotation[2][2], -0.132],
        [0, 0, 0, 1]
    ])
    T_camera_to_base = T_ee_to_base @ T_camera_to_ee
    robot_points_homogeneous = (T_camera_to_base @ trans_array.T).T
    robot_points = robot_points_homogeneous[:3]
    return robot_points 


class RosCameraApp:
    def __init__(self, interactive_mode=False):
        # Params (change via ROS params or launch)
        self.color_topic = rospy.get_param("~color_topic", "/camera/color/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.info_topic  = rospy.get_param("~camera_info_topic", "/camera/color/camera_info")
        self.queue_size  = rospy.get_param("~queue_size", 10)
        self.slop        = rospy.get_param("~sync_slop", 0.05)  # seconds
        self.window_name = rospy.get_param("~window_name", "3D Point Measurement")
        self.save_dir    = rospy.get_param("~save_dir", "captures")
        self.depth_scale_override = rospy.get_param("~depth_scale", 0.0)

        self.bridge = CvBridge()
        self.caminfo_msg = None

        # Camera model + readiness flag
        self.cam_model = PinholeCameraModel() if HAS_IG else None
        self.cam_model_ready = False

        self.interactive_mode = interactive_mode

        # Shared frame buffers
        self.lock = threading.Lock()
        self.color = None       # np.uint8 BGR
        self.depth = None       # float32 meters
        self.encoding_depth = None
        self.last_stamp = None

        # Set up subscribers with approx time sync
        color_sub = message_filters.Subscriber(self.color_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        info_sub  = message_filters.Subscriber(self.info_topic,  CameraInfo)
        ats = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub, info_sub], queue_size=self.queue_size, slop=self.slop)
        ats.registerCallback(self.sync_cb)

        rospy.loginfo("ROS camera app initialized.")
        rospy.loginfo("Subscribed:\n  color: %s\n  depth: %s\n  info : %s",
                      self.color_topic, self.depth_topic, self.info_topic)

    def sync_cb(self, color_msg, depth_msg, info_msg):
        try:
            color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
            self.encoding_depth = depth_msg.encoding

            if depth_msg.encoding == "16UC1":
                depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                depth_m = depth_raw.astype(np.float32) * 0.001  # mm -> m
            elif depth_msg.encoding in ("32FC1", "TYPE_32FC1"):
                depth_m = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                if depth_m.dtype != np.float32:
                    depth_m = depth_m.astype(np.float32)
            else:
                depth_m = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough").astype(np.float32)

            with self.lock:
                self.color = color
                self.depth = depth_m
                self.caminfo_msg = info_msg
                self.last_stamp = color_msg.header.stamp

            # Initialize/refresh camera model
            if HAS_IG and self.cam_model is not None:
                try:
                    self.cam_model.fromCameraInfo(info_msg)
                    self.cam_model_ready = True
                except Exception as e:
                    rospy.logwarn("fromCameraInfo failed: %s", e)
                    self.cam_model_ready = False

        except Exception as e:
            rospy.logwarn("Sync callback error: %s", e)


class ArucoGridDetector:
    """ArUco detector that fuses multiple markers using solvePnP"""
    
    def __init__(self, marker_size=None, marker_positions=None):
        # Initialize ROS node
        rospy.init_node('aruco_grid_detector', anonymous=True)
        
        self.app = RosCameraApp(interactive_mode=False) 
        self.bridge = CvBridge()
        
        # ArUco detector setup
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        
        # Marker configuration
        self.marker_size = marker_size if marker_size is not None else manual_marker_size
        self.marker_positions = marker_positions if marker_positions is not None else GRIPPER_MARKER_POSITIONS
        
        rospy.loginfo(f"ArUco marker size: {self.marker_size} meters")
        rospy.loginfo(f"Grid configuration: {len(self.marker_positions)} markers")
        rospy.loginfo("ArUco Grid Detector initialized")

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
    
    def detect_markers_individual(self):
        """Detect individual ArUco markers (for debugging/visualization)"""
        image = self.app.color.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect ArUco markers
        corners, ids, rejected = self.detector.detectMarkers(gray)
        
        detected_markers = {}
        
        if ids is not None and len(ids) > 0:
            # Draw detected markers
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            
            for i, (corner, marker_id) in enumerate(zip(corners, ids)):
                marker_id = marker_id[0]
                detected_markers[marker_id] = {
                    'corners': corner[0],  # 4x2 array of corner positions
                    'center': np.mean(corner[0], axis=0)
                }
                
                # Draw center
                center = detected_markers[marker_id]['center'].astype(int)
                cv2.circle(image, tuple(center), 5, (0, 255, 0), -1)
                cv2.putText(image, f"ID: {marker_id}", 
                           (center[0] + 10, center[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return detected_markers, image
    
    def estimate_marker_positions_from_current_pose(self, current_ee_pos, current_ee_quat):
        """
        Helper function: Detect markers and estimate their positions in gripper frame
        assuming the gripper is at a known pose. Useful for calibration!
        
        This helps you measure the actual marker positions on your gripper.
        
        Usage:
        1. Put gripper in a known pose
        2. Run this function
        3. Use output to update GRIPPER_MARKER_POSITIONS configuration
        """
        camera_matrix, dist_coeffs = self.get_camera_matrix()
        if camera_matrix is None:
            return None
        
        detected_markers, _ = self.detect_markers_individual()
        
        if len(detected_markers) == 0:
            print("No markers detected for calibration")
            return None
        
        print("\n" + "="*70)
        print("  MARKER POSITION CALIBRATION")
        print("="*70)
        print(f"Detected {len(detected_markers)} markers")
        print()
        
        # Get transformation from camera to robot base
        ee_rot = R.from_quat(current_ee_quat).as_matrix()
        ee_pos = np.array(current_ee_pos)
        T_ee_to_base = np.eye(4)
        T_ee_to_base[:3, :3] = ee_rot
        T_ee_to_base[:3, 3] = ee_pos
        
        camera_rotation = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
        T_camera_to_ee = np.eye(4)
        T_camera_to_ee[:3, :3] = camera_rotation
        T_camera_to_ee[:3, 3] = np.array([0.024, 0.06, -0.132])
        
        T_camera_to_base = T_ee_to_base @ T_camera_to_ee
        T_base_to_camera = np.linalg.inv(T_camera_to_base)
        
        # For each marker, estimate its 3D position
        estimated_positions = {}
        
        for marker_id, marker_data in detected_markers.items():
            # Estimate individual marker pose
            half_size = self.marker_size / 2.0
            obj_points = np.array([
                [-half_size, -half_size, 0],
                [half_size, -half_size, 0],
                [half_size, half_size, 0],
                [-half_size, half_size, 0]
            ], dtype=np.float32)
            
            img_points = marker_data['corners'].astype(np.float32)
            
            success, rvec, tvec = cv2.solvePnP(
                obj_points, img_points, camera_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                # Marker position in camera frame
                marker_pos_camera = tvec.flatten()
                
                # Transform to base frame
                marker_pos_camera_homo = np.append(marker_pos_camera, 1)
                marker_pos_base_homo = T_camera_to_base @ marker_pos_camera_homo
                marker_pos_base = marker_pos_base_homo[:3]
                
                # Transform to gripper frame (relative to EE)
                marker_pos_base_homo = np.append(marker_pos_base, 1)
                T_base_to_ee = np.linalg.inv(T_ee_to_base)
                marker_pos_ee_homo = T_base_to_ee @ marker_pos_base_homo
                marker_pos_ee = marker_pos_ee_homo[:3]
                
                estimated_positions[marker_id] = marker_pos_ee
                
                print(f"Marker {marker_id}:")
                print(f"  Camera frame: {marker_pos_camera}")
                print(f"  Base frame: {marker_pos_base}")
                print(f"  Gripper/EE frame: {marker_pos_ee}")
                print()
        
        print("Copy this into your configuration:")
        print("GRIPPER_MARKER_POSITIONS = {")
        for marker_id in sorted(estimated_positions.keys()):
            pos = estimated_positions[marker_id]
            print(f"    {marker_id}: [{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}],")
        print("}")
        print("="*70)
        print()
        
        return estimated_positions
    
    def estimate_gripper_pose_fused(self, use_ransac=True, min_markers=4):
        """
        Estimate gripper pose by fusing ALL detected markers with a single solvePnP call.
        This is the key advantage - all markers contribute to a single robust estimate!
        
        Args:
            use_ransac: If True, use solvePnPRansac for robustness against outliers
            min_markers: Minimum number of markers required for pose estimation
        
        Returns:
            pose_result: Dict with rotation, translation, and statistics, or None if failed
        """
        camera_matrix, dist_coeffs = self.get_camera_matrix()
        if camera_matrix is None:
            rospy.logerr("Camera matrix not available")
            return None
        
        # Detect all markers
        detected_markers, image = self.detect_markers_individual()
        
        if len(detected_markers) < min_markers:
            rospy.logwarn(f"Detected only {len(detected_markers)} markers, need at least {min_markers}")
            return None
        
        print(f"✓ Detected {len(detected_markers)} markers: IDs {sorted(detected_markers.keys())}")
        
        # Build correspondence arrays for solvePnP
        # We'll concatenate all corners from all detected markers
        object_points_list = []  # 3D points in gripper frame
        image_points_list = []   # 2D points in image
        marker_ids_used = []
        
        half_size = self.marker_size / 2.0
        
        for marker_id, marker_data in detected_markers.items():
            if marker_id not in self.marker_positions:
                rospy.logwarn(f"Marker ID {marker_id} not in predefined positions, skipping")
                continue
            
            # Get marker center position in gripper frame
            marker_center_3d = np.array(self.marker_positions[marker_id])
            
            # Define 4 corners relative to marker center in gripper frame
            # ArUco marker corners order: bottom-left, bottom-right, top-right, top-left
            # when looking at the marker in standard orientation
            corners_3d = np.array([
                marker_center_3d + [-half_size, -half_size, 0],  # bottom-left
                marker_center_3d + [half_size, -half_size, 0],   # bottom-right
                marker_center_3d + [half_size, half_size, 0],     # top-right
                marker_center_3d + [-half_size, half_size, 0],    # top-left
            ], dtype=np.float32)
            
            # Get corresponding 2D image points
            corners_2d = marker_data['corners'].astype(np.float32)
            
            # Add to lists
            object_points_list.append(corners_3d)
            image_points_list.append(corners_2d)
            marker_ids_used.append(marker_id)
        
        if len(marker_ids_used) < min_markers:
            rospy.logwarn(f"Only {len(marker_ids_used)} markers have known positions, need {min_markers}")
            return None
        
        # Concatenate all points
        object_points = np.vstack(object_points_list)  # Shape: (N*4, 3)
        image_points = np.vstack(image_points_list)    # Shape: (N*4, 2)
        
        print(f"✓ Using {len(marker_ids_used)} markers → {len(object_points)} point correspondences")
        
        # Estimate pose using solvePnP with ALL points
        success = False
        rvec = None
        tvec = None
        inliers = None
        
        if use_ransac:
            # Try RANSAC first with relaxed parameters
            for reproj_threshold in [15.0, 20.0, 30.0]:  # Try progressively more relaxed thresholds
                success, rvec, tvec, inliers = cv2.solvePnPRansac(
                    object_points, image_points, camera_matrix, dist_coeffs,
                    reprojectionError=reproj_threshold,
                    confidence=0.95,  # Slightly lower confidence for more flexibility
                    iterationsCount=1000,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                
                if success and inliers is not None and len(inliers) >= 8:  # Need at least 8 points (2 markers)
                    inlier_ratio = len(inliers) / len(object_points)
                    print(f"✓ RANSAC succeeded (threshold={reproj_threshold:.1f}px): {len(inliers)}/{len(object_points)} inliers ({inlier_ratio*100:.1f}%)")
                    break
                else:
                    print(f"  RANSAC attempt with threshold={reproj_threshold:.1f}px: {'failed' if not success else f'only {len(inliers) if inliers is not None else 0} inliers'}")
            
            # If RANSAC still failed, fall back to standard solvePnP
            if not success or inliers is None or len(inliers) < 8:
                print("⚠ RANSAC failed with all thresholds, falling back to standard solvePnP")
                use_ransac = False
        
        if not use_ransac:
            # Standard solvePnP - uses all points, gives us a result even if some points are outliers
            success, rvec, tvec = cv2.solvePnP(
                object_points, image_points, camera_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            inliers = None
            
            if success:
                print(f"✓ Standard solvePnP succeeded with all {len(object_points)} points")
            else:
                print("✗ Both RANSAC and standard solvePnP failed")
                return None
        
        if not success:
            return None
        
        # Convert rotation vector to matrix
        R_gripper_cam, _ = cv2.Rodrigues(rvec)
        
        # Calculate reprojection error for quality assessment
        projected_points, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, dist_coeffs
        )
        projected_points = projected_points.reshape(-1, 2)
        reprojection_errors = np.linalg.norm(image_points - projected_points, axis=1)
        mean_error = np.mean(reprojection_errors)
        max_error = np.max(reprojection_errors)
        median_error = np.median(reprojection_errors)
        
        print(f"  Reprojection error: mean={mean_error:.2f} px, median={median_error:.2f} px, max={max_error:.2f} px")
        
        # Show per-marker reprojection errors for debugging
        print(f"  Per-marker errors:")
        for i, marker_id in enumerate(marker_ids_used):
            marker_errors = reprojection_errors[i*4:(i+1)*4]
            marker_mean_error = np.mean(marker_errors)
            print(f"    Marker {marker_id}: {marker_mean_error:.2f} px (corners: {marker_errors})")
        
        # Quality warning
        if mean_error > 5.0:
            print(f"  ⚠ WARNING: High reprojection error! This suggests:")
            print(f"     - Marker positions in GRIPPER_MARKER_POSITIONS may not match your physical setup")
            print(f"     - Camera calibration may be inaccurate")
            print(f"     - Markers may not be coplanar as expected")
        
        # Visualize the estimated pose
        cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, 
                         rvec, tvec, self.marker_size * 2)
        
        # Save visualization
        cv2.imwrite("/tmp/aruco_grid_detection.jpg", image)
        print("  Saved visualization to /tmp/aruco_grid_detection.jpg")
        
        return {
            'rvec': rvec.flatten(),
            'tvec': tvec.flatten(),
            'rotation_matrix': R_gripper_cam,
            'num_markers': len(marker_ids_used),
            'marker_ids': marker_ids_used,
            'num_points': len(object_points),
            'mean_reprojection_error': mean_error,
            'max_reprojection_error': max_error,
            'inliers': inliers,
            'success': True
        }


def compute_gripper_orientation_from_markers(marker_positions, marker_id_0=0, marker_id_1=1):
    """
    Compute gripper orientation from two specific markers (e.g., ID 0 and 1).
    This defines the finger-to-finger direction.
    
    Args:
        marker_positions: Dict of marker positions in gripper frame
        marker_id_0, marker_id_1: IDs of markers defining the finger direction
    
    Returns:
        Gripper axes in gripper frame (x, y, z unit vectors)
    """
    if marker_id_0 not in marker_positions or marker_id_1 not in marker_positions:
        rospy.logerr(f"Markers {marker_id_0} or {marker_id_1} not in marker positions")
        return None
    
    p0 = np.array(marker_positions[marker_id_0])
    p1 = np.array(marker_positions[marker_id_1])
    
    # Direction from marker 0 to marker 1 (e.g., along finger opening)
    direction = p1 - p0
    direction_norm = np.linalg.norm(direction)
    
    if direction_norm < 1e-6:
        rospy.logerr("Markers 0 and 1 are too close together")
        return None
    
    x_gripper = direction / direction_norm
    
    # Assume markers are on a plane with normal pointing "up" in gripper frame
    # If markers are at z=0 in gripper frame, normal is [0, 0, 1]
    z_gripper = np.array([0.0, 0.0, 1.0])
    
    # Make z perpendicular to x
    z_gripper = z_gripper - np.dot(z_gripper, x_gripper) * x_gripper
    z_gripper = z_gripper / np.linalg.norm(z_gripper)
    
    # y completes the right-handed frame
    y_gripper = np.cross(z_gripper, x_gripper)
    
    return x_gripper, y_gripper, z_gripper


if __name__ == '__main__':
    try:
        print("="*70)
        print("  ArUco Grid-Based Gripper Pose Estimation")
        print("="*70)
        print()
        print("Usage:")
        print("  python3 grasp_vaccumbase_grid.py           # Normal mode")
        print("  python3 grasp_vaccumbase_grid.py --calibrate  # Calibration mode")
        print("="*70)
        print()
        
        # Check for calibration mode
        import sys
        CALIBRATION_MODE = '--calibrate' in sys.argv or '-c' in sys.argv
        
        if CALIBRATION_MODE:
            print("📐 CALIBRATION MODE")
            print("   This will help you measure marker positions on your gripper")
            print()
        
        # Initialize arm interface
        print("⏳ Initializing arm interface...")
        ArmManager.register("ArmInterface")
        manager = ArmManager(address=(NUC_HOSTNAME, ARM_RPC_PORT), authkey=RPC_AUTHKEY)
        manager.connect()
        arm_interface = manager.ArmInterface()
        print("✓ Arm interface connected\n")
        
        # Initialize ArUco grid detector
        print("⏳ Initializing ArUco grid detector...")
        detector = ArucoGridDetector(
            marker_size=manual_marker_size,
            marker_positions=GRIPPER_MARKER_POSITIONS
        )
        time.sleep(1)  # Wait for camera to stabilize
        print("✓ Detector ready\n")
        
        # Get current robot state
        current_state = arm_interface.get_state()['ee_pos']
        current_position = current_state[:3]
        current_orientation = current_state[3:]
        
        print(f"Current EE position: {current_position}")
        print(f"Current EE orientation (quat): {current_orientation}\n")
        
        # =====================================================================
        # CALIBRATION MODE: Estimate marker positions
        # =====================================================================
        if CALIBRATION_MODE:
            print("📐 Running calibration to estimate marker positions...")
            print("   Make sure your gripper is visible to the camera!")
            print()
            
            estimated_positions = detector.estimate_marker_positions_from_current_pose(
                current_position, current_orientation
            )
            
            if estimated_positions:
                print("✓ Calibration complete!")
                print("  Update lines 38-75 in the script with the positions shown above.")
            else:
                print("✗ Calibration failed - no markers detected")
            
            sys.exit(0)
        
        # =====================================================================
        # MAIN DETECTION: Fuse all markers with single solvePnP
        # =====================================================================
        print("🔍 Detecting markers and estimating gripper pose...")
        print("-" * 70)
        
        pose_result = detector.estimate_gripper_pose_fused(
            use_ransac=True,  # Use RANSAC for robustness
            min_markers=4      # Require at least 4 markers
        )
        
        if pose_result is None:
            rospy.logerr("Failed to estimate gripper pose")
            sys.exit(1)
        
        print()
        print("="*70)
        print("  FUSED POSE ESTIMATION RESULTS")
        print("="*70)
        print(f"  Markers used: {pose_result['marker_ids']}")
        print(f"  Total points: {pose_result['num_points']}")
        print(f"  Mean reprojection error: {pose_result['mean_reprojection_error']:.2f} px")
        print(f"  Max reprojection error: {pose_result['max_reprojection_error']:.2f} px")
        print()
        
        # Transform gripper pose from camera frame to robot base frame
        R_gripper_cam = pose_result['rotation_matrix']
        t_gripper_cam = pose_result['tvec']
        
        print(f"  Gripper center in camera frame: {t_gripper_cam}")
        
        # Transform to robot base frame
        ee_rot = R.from_quat(current_orientation).as_matrix()
        ee_pos = np.array(current_position)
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
        
        # Gripper pose in base frame
        R_gripper_base = R_camera_to_base @ R_gripper_cam
        t_gripper_cam_homo = np.append(t_gripper_cam, 1)
        t_gripper_base = transform_slam2robotframe(t_gripper_cam_homo, current_position, current_orientation)
        
        print(f"  Gripper center in base frame: {t_gripper_base}")
        
        # Extract gripper normal (z-axis of gripper frame)
        gripper_normal_base = R_gripper_base[:, 2]
        print(f"  Gripper normal in base frame: {gripper_normal_base}")
        print()
        
        # =====================================================================
        # Compute target pose using FUSED orientation (all markers)
        # =====================================================================
        print("="*70)
        print("  TARGET GRIPPER POSE (from fused multi-marker estimation)")
        print("="*70)
        
        # Use the fused orientation directly - this is already optimally computed
        # from ALL detected markers by solvePnP!
        rotation_target = R.from_matrix(R_gripper_base)
        quaternion_target = rotation_target.as_quat()  # [x, y, z, w]
        
        # Extract gripper frame axes for visualization
        x_gripper_base = R_gripper_base[:, 0]  # x-axis
        y_gripper_base = R_gripper_base[:, 1]  # y-axis
        z_gripper_base = R_gripper_base[:, 2]  # z-axis (normal)
        
        print("  Fused Gripper Frame Axes (in base frame):")
        print(f"    x-axis: {x_gripper_base}")
        print(f"    y-axis: {y_gripper_base}")
        print(f"    z-axis (normal): {z_gripper_base}")
        print()
        
        # Optional: Show finger direction if markers 0 and 1 are detected
        if 0 in pose_result['marker_ids'] and 1 in pose_result['marker_ids']:
            T_gripper_to_base = np.eye(4)
            T_gripper_to_base[:3, :3] = R_gripper_base
            T_gripper_to_base[:3, 3] = t_gripper_base
            
            p0_gripper = np.append(GRIPPER_MARKER_POSITIONS[0], 1)
            p0_base = (T_gripper_to_base @ p0_gripper)[:3]
            
            p1_gripper = np.append(GRIPPER_MARKER_POSITIONS[1], 1)
            p1_base = (T_gripper_to_base @ p1_gripper)[:3]
            
            finger_direction = p1_base - p0_base
            finger_distance = np.linalg.norm(finger_direction)
            
            print(f"  Reference (markers 0→1):")
            print(f"    Distance: {finger_distance:.4f} m")
            print(f"    Direction: {finger_direction / finger_distance}")
            print()
        
        # Calculate target EE position: gripper center + offset along normal
        height_offset = 0.1  # 10 cm above gripper center
        
        # Ensure normal points "up" (away from gripper, typically positive z)
        if z_gripper_base[2] < 0:
            z_gripper_base_up = -z_gripper_base
        else:
            z_gripper_base_up = z_gripper_base
        
        ee_target_position = t_gripper_base + z_gripper_base_up * height_offset
        
        print("  Target End Effector Pose:")
        print(f"    Position: {ee_target_position}")
        print(f"    Orientation (quat): {quaternion_target}")
        print(f"    Height offset: {height_offset:.3f} m above gripper center")
        print()
        
        # Compare with current
        print("  Comparison with Current EE Pose:")
        current_quat_norm = current_orientation / np.linalg.norm(current_orientation)
        quat_diff1 = np.linalg.norm(quaternion_target - current_quat_norm)
        quat_diff2 = np.linalg.norm(quaternion_target + current_quat_norm)  # quaternion double cover
        quat_diff = min(quat_diff1, quat_diff2)
        pos_diff = np.linalg.norm(ee_target_position - current_position)
        
        print(f"    Position difference: {pos_diff:.4f} m")
        print(f"    Orientation difference: {quat_diff:.4f}")
        print()
        
        print("  ✓ Advantage: This orientation uses ALL {} markers".format(pose_result['num_markers']))
        print("    → Much more robust than using just 2 markers!")
        print()
        
        print("="*70)
        print()
        
        # Ask user if they want to move
        user_input = input("Move robot to target pose? (y/n): ")
        if user_input.lower() == 'y':
            print("🤖 Moving robot to target pose...")
            arm_interface.set_ee_pose(ee_target_position, quaternion_target)
            print("✓ Motion complete!")
        else:
            print("Skipping motion.")
        
        print()
        print("="*70)
        print("  Detection complete!")
        print("="*70)
            
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"Error: {e}")
        import traceback
        traceback.print_exc()

