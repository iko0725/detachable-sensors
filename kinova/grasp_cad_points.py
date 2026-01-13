#!/usr/bin/env python3
"""
CAD Model Point-Based Grasping

This script allows you to:
1. Load a CAD model (PLY file)
2. Manually select 4 points in the CAD model
3. Find those 4 points in the current camera image using feature matching
4. Calculate 3D positions and use left-upper and right-below points as p0 and p1
5. Compute gripper pose similar to AprilTag approach
"""

import os
import sys
import rospy
import cv2
import numpy as np
import json
import time
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import threading
from datetime import datetime
import message_filters

# Optional, but handy for robust projection math
try:
    from image_geometry import PinholeCameraModel
    HAS_IG = True
except Exception:
    HAS_IG = False

from arm_interface import ArmInterface, ArmManager, NUC_HOSTNAME, ARM_RPC_PORT, RPC_AUTHKEY


def transform_cameraframe2robotbase(trans_array, current_cartesian_pos, current_cartesian_ori):
    """Transform point from camera frame to robot base frame"""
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
    """ROS camera subscriber for synchronized color, depth, and camera info"""
    def __init__(self, interactive_mode=False):
        self.color_topic = rospy.get_param("~color_topic", "/camera/color/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.info_topic = rospy.get_param("~camera_info_topic", "/camera/color/camera_info")
        self.queue_size = rospy.get_param("~queue_size", 10)
        self.slop = rospy.get_param("~sync_slop", 0.05)
        self.window_name = rospy.get_param("~window_name", "CAD Point Detection")
        self.save_dir = rospy.get_param("~save_dir", "captures")
        self.depth_scale_override = rospy.get_param("~depth_scale", 0.0)

        self.bridge = CvBridge()
        self.caminfo_msg = None
        self.cam_model = PinholeCameraModel() if HAS_IG else None
        self.cam_model_ready = False
        self.interactive_mode = interactive_mode

        # Shared frame buffers
        self.lock = threading.Lock()
        self.color = None
        self.depth = None
        self.encoding_depth = None
        self.last_stamp = None

        # Set up subscribers with approx time sync
        color_sub = message_filters.Subscriber(self.color_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        info_sub = message_filters.Subscriber(self.info_topic, CameraInfo)
        ats = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub, info_sub], queue_size=self.queue_size, slop=self.slop)
        ats.registerCallback(self.sync_cb)

        if self.interactive_mode:
            os.makedirs(self.save_dir, exist_ok=True)
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        rospy.loginfo("ROS camera app initialized.")
        rospy.loginfo("Subscribed:\n  color: %s\n  depth: %s\n  info : %s",
                      self.color_topic, self.depth_topic, self.info_topic)

    def depth_scale(self, encoding):
        if float(self.depth_scale_override) > 0:
            return float(self.depth_scale_override)
        return 0.001 if encoding == "16UC1" else 1.0

    def sync_cb(self, color_msg, depth_msg, info_msg):
        try:
            color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
            self.encoding_depth = depth_msg.encoding

            if depth_msg.encoding == "16UC1":
                depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                depth_m = depth_raw.astype(np.float32) * self.depth_scale("16UC1")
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

            if HAS_IG and self.cam_model is not None:
                try:
                    self.cam_model.fromCameraInfo(info_msg)
                    self.cam_model_ready = True
                except Exception as e:
                    rospy.logwarn("fromCameraInfo failed: %s", e)
                    self.cam_model_ready = False

        except Exception as e:
            rospy.logwarn("Sync callback error: %s", e)

    def intrinsics_from_info(self):
        if self.caminfo_msg is None:
            return None
        K = self.caminfo_msg.K
        fx, fy = K[0], K[4]
        cx, cy = K[2], K[5]
        return fx, fy, cx, cy

    def pixel_to_3d(self, u, v):
        """Return (X,Y,Z) in camera frame (meters) using depth at (u,v)"""
        with self.lock:
            depth = None if self.depth is None else self.depth.copy()
            caminfo = self.caminfo_msg

        if depth is None or caminfo is None:
            return None, "No depth or intrinsics."

        h, w = depth.shape
        if not (0 <= u < w and 0 <= v < h):
            return None, "Pixel out of bounds."

        Z = float(depth[v, u])
        if not np.isfinite(Z) or Z <= 0:
            return None, "No valid depth here."

        if HAS_IG and self.cam_model_ready:
            try:
                ray = self.cam_model.projectPixelTo3dRay((u, v))
                ray = np.array(ray, dtype=np.float32)
                n = np.linalg.norm(ray)
                if n > 0:
                    ray /= n
                XYZ = ray * Z
                return XYZ.tolist(), "Success"
            except Exception as e:
                pass

        intr = self.intrinsics_from_info()
        if intr is None:
            return None, "No intrinsics."
        fx, fy, cx, cy = intr
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        return [X, Y, Z], "Success"


def select_points_in_cad_model(cad_file_path, scale_factor=None):
    """
    Load CAD model and allow user to select 4 points interactively.
    
    Args:
        cad_file_path: Path to CAD model file (PLY, OBJ, etc.)
    
    Returns:
        List of 4 selected 3D points (Nx3 numpy array)
    """
    print(f"\n📁 Loading CAD model from: {cad_file_path}")
    
    # Load CAD model
    if cad_file_path.endswith('.ply'):
        pcd = o3d.io.read_point_cloud(cad_file_path)
    elif cad_file_path.endswith('.obj') or cad_file_path.endswith('.stp') or cad_file_path.endswith('.mtl') :
        mesh = o3d.io.read_triangle_mesh(cad_file_path)
        pcd = mesh.sample_points_uniformly(number_of_points=10000)
    else:
        raise ValueError(f"Unsupported file format: {cad_file_path}")
    
    if len(pcd.points) == 0:
        raise ValueError(f"Failed to load CAD model from {cad_file_path}")
    
    points = np.asarray(pcd.points)
    print(f"✅ Loaded {len(points)} points from CAD model")
    
    print("\n" + "="*60)
    print("📊 CAD Model Point Selection")
    print("="*60)
    print("Instructions:")
    print("  1. SHIFT+Click on 4 points in the CAD model")
    print("  2. Points will be selected in order")
    print("  3. Press 'Q' or close window when done")
    print("="*60 + "\n")
    
    # Create visualizer
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name="CAD Model - Select 4 points (SHIFT+Click)", width=1024, height=768)
    vis.add_geometry(pcd)
    
    # Set view
    ctr = vis.get_view_control()
    ctr.set_zoom(0.8)
    
    print("🖱️  SHIFT+Click on the CAD model to select 4 points...")
    
    # Run visualizer
    vis.run()
    
    # Get picked points
    picked_indices = vis.get_picked_points()
    vis.destroy_window()
    
    if len(picked_indices) < 4:
        raise ValueError(f"Only {len(picked_indices)} points selected. Need 4 points.")
    
    # Get selected points
    selected_points = []
    for idx in picked_indices[:4]:
        if idx < len(points):
            selected_points.append(points[idx].copy())
        else:
            raise ValueError(f"Invalid point index: {idx}")
    
    selected_points = np.array(selected_points)
    
    print(f"\n✅ Selected 4 points from CAD model:")
    for i, pt in enumerate(selected_points):
        print(f"   Point {i+1}: ({pt[0]:.4f}, {pt[1]:.4f}, {pt[2]:.4f})")
    
    # Calculate distances between points to detect unit
    print(f"\n📏 Distances between points (raw CAD units):")
    distances = []
    for i in range(4):
        for j in range(i+1, 4):
            dist = np.linalg.norm(selected_points[i] - selected_points[j])
            distances.append(dist)
            print(f"   Point {i+1} to Point {j+1}: {dist:.4f} units")
    
    # Detect likely unit based on distances
    # Typical object sizes:
    # - Small object: 0.01-0.1m (10-100mm)
    # - Medium object: 0.1-0.5m (100-500mm)
    # - Large object: 0.5-2m
    avg_dist = np.mean(distances)
    max_dist = np.max(distances)
    min_dist = np.min(distances)
    
    print(f"\n   Average distance: {avg_dist:.4f} units")
    print(f"   Min distance: {min_dist:.4f} units")
    print(f"   Max distance: {max_dist:.4f} units")
    
    # Suggest scale factor
    # If distances are 10-100, likely millimeters (scale = 0.001)
    # If distances are 0.01-0.1, likely meters (scale = 1.0)
    # If distances are 0.1-1.0, likely decimeters (scale = 0.1)
    # If distances are 1-10, likely centimeters (scale = 0.01)
    
    if avg_dist > 1.0 and avg_dist < 1000.0:
        # Likely millimeters
        suggested_scale = 0.001
        suggested_unit = "millimeters"
    elif avg_dist > 0.1 and avg_dist < 1.0:
        # Likely decimeters
        suggested_scale = 0.1
        suggested_unit = "decimeters"
    elif avg_dist > 0.01 and avg_dist < 0.1:
        # Likely centimeters
        suggested_scale = 0.01
        suggested_unit = "centimeters"
    elif avg_dist < 0.01:
        # Likely already in meters
        suggested_scale = 1.0
        suggested_unit = "meters"
    else:
        # Very large, might be meters but check
        suggested_scale = 1.0
        suggested_unit = "meters (or very large object)"
    
    print(f"\n   💡 Detected unit: Likely {suggested_unit}")
    print(f"   💡 Suggested scale factor: {suggested_scale}")
    print(f"   💡 Scaled average distance: {avg_dist * suggested_scale:.4f} m")
    
    # Apply scale factor
    if scale_factor is None:
        # Try to get from ROS param if available
        try:
            scale_factor = rospy.get_param("~cad_scale", suggested_scale)
            if abs(scale_factor - suggested_scale) > 1e-6:
                print(f"   ⚠️  Using custom scale factor: {scale_factor} (from ROS param ~cad_scale)")
            else:
                print(f"   ✅ Using detected scale factor: {scale_factor}")
        except:
            # If ROS not initialized yet, use suggested scale
            scale_factor = suggested_scale
            print(f"   ✅ Using detected scale factor: {scale_factor}")
            print(f"   💡 To override, pass scale_factor parameter or set ROS param: ~cad_scale")
    else:
        print(f"   ⚠️  Using provided scale factor: {scale_factor}")
    
    selected_points_scaled = selected_points * scale_factor
    
    print(f"\n📏 Scaled distances between points (in meters):")
    for i in range(4):
        for j in range(i+1, 4):
            dist = np.linalg.norm(selected_points_scaled[i] - selected_points_scaled[j])
            print(f"   Point {i+1} to Point {j+1}: {dist:.4f} m")
    
    return selected_points_scaled


def find_points_in_image(cad_points_3d, camera_app, current_state):
    """
    Find the 4 CAD points in the current camera image using PnP (Perspective-n-Point).
    Uses known 3D positions from CAD model and 2D pixel coordinates to solve for pose.
    No depth information needed!
    
    Args:
        cad_points_3d: 4x3 array of 3D points from CAD model (in CAD model's coordinate frame)
        camera_app: RosCameraApp instance
        current_state: Current robot state [x, y, z, qx, qy, qz, qw]
    
    Returns:
        List of dicts with point info including pixel locations and 3D positions in base frame
    """
    with camera_app.lock:
        if camera_app.color is None:
            raise ValueError("Camera frames not available")
        color_image = camera_app.color.copy()
        caminfo = camera_app.caminfo_msg
    
    if caminfo is None:
        raise ValueError("Camera info not available")
    
    print("\n🔍 Finding CAD points in camera image using PnP...")
    print("   No depth needed - using known distances from CAD model!")
    
    # Get camera intrinsics
    K = caminfo.K
    camera_matrix = np.array([
        [K[0], K[1], K[2]],
        [K[3], K[4], K[5]],
        [K[6], K[7], K[8]]
    ])
    dist_coeffs = np.array(caminfo.D) if len(caminfo.D) > 0 else np.zeros(5)
    
    # Step 1: User clicks on 4 points in the image (2D pixel coordinates)
    print("\n🖱️  Please click on the 4 CAD points in the camera image (in the same order as CAD selection)")
    print("   Click on the image window to select points...")
    
    image_points_2d = []
    click_count = [0]
    display_image = color_image.copy()
    
    def on_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if click_count[0] < 4:
                image_points_2d.append([x, y])
                click_count[0] += 1
                print(f"   Point {click_count[0]} selected at pixel ({x}, {y})")
                
                # Draw marker on image
                cv2.circle(display_image, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(display_image, f"P{click_count[0]}", (x+10, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.namedWindow("Select CAD Points (Click 4 points)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Select CAD Points (Click 4 points)", on_mouse_click)
    
    while click_count[0] < 4:
        cv2.imshow("Select CAD Points (Click 4 points)", display_image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        rospy.sleep(0.1)
    
    cv2.destroyAllWindows()
    
    if len(image_points_2d) < 4:
        raise ValueError(f"Only {len(image_points_2d)} points selected. Need 4 points.")
    
    image_points_2d = np.array(image_points_2d, dtype=np.float32)
    object_points_3d = np.array(cad_points_3d, dtype=np.float32)
    
    print(f"\n   Image points (2D): {image_points_2d}")
    print(f"   CAD points (3D): {object_points_3d}")
    
    # Step 2: Use solvePnP to find the transformation from CAD model frame to camera frame
    print("\n   Solving PnP to find CAD model pose in camera frame...")
    print(f"   Input 3D points (CAD frame, should be in meters):")
    for i, pt in enumerate(object_points_3d):
        print(f"     Point {i+1}: [{pt[0]:.6f}, {pt[1]:.6f}, {pt[2]:.6f}] m")
    
    # Try different PnP solvers - EPNP works well with 4 points
    # SOLVEPNP_EPNP: Efficient PnP, works with 4+ points, no initial guess needed
    # SOLVEPNP_ITERATIVE: Requires initial guess, can fail with 4 points
    # SOLVEPNP_UPNP: Universal PnP, also works with 4+ points
    
    try:
        success, rvec, tvec = cv2.solvePnP(
            object_points_3d,  # 3D points in CAD model frame (should be in meters)
            image_points_2d,   # 2D points in image
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_EPNP  # EPNP works better with 4 points
        )
        
        if not success:
            raise ValueError("solvePnP returned False")
            
    except cv2.error as e:
        # If EPNP fails, try UPNP as fallback
        print(f"   ⚠️  EPNP failed: {e}")
        print(f"   Trying UPNP as fallback...")
        try:
            success, rvec, tvec = cv2.solvePnP(
                object_points_3d,
                image_points_2d,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_UPNP
            )
            if not success:
                raise ValueError("UPNP also returned False")
        except cv2.error as e2:
            raise ValueError(f"Both EPNP and UPNP failed. EPNP error: {e}, UPNP error: {e2}")
    
    if not success:
        raise ValueError("Failed to solve PnP - cannot find CAD model pose")
    
    # Convert rotation vector to rotation matrix
    R_cad_to_cam, _ = cv2.Rodrigues(rvec)
    t_cad_to_cam = tvec.flatten()
    
    print(f"   ✅ PnP solved successfully!")
    print(f"   Translation (CAD origin to camera): [{t_cad_to_cam[0]:.4f}, {t_cad_to_cam[1]:.4f}, {t_cad_to_cam[2]:.4f}] m")
    print(f"   Distance from camera: {np.linalg.norm(t_cad_to_cam):.4f} m")
    
    # Check if distance seems reasonable (should be 0.1m to 2m for close objects)
    camera_distance = np.linalg.norm(t_cad_to_cam)
    if camera_distance > 10.0:
        print(f"   ⚠️  WARNING: Object appears very far ({camera_distance:.2f}m)!")
        print(f"   ⚠️  This suggests a unit mismatch. Check CAD model scale factor.")
        print(f"   ⚠️  If object is close, CAD model is likely in millimeters (scale=0.001)")
    elif camera_distance < 0.05:
        print(f"   ⚠️  WARNING: Object appears very close ({camera_distance:.2f}m)!")
        print(f"   ⚠️  This might indicate wrong scale or measurement error.")
    else:
        print(f"   ✅ Distance looks reasonable for close-range object")
    
    # Step 3: Transform CAD points from CAD frame to camera frame
    cad_points_cam = (R_cad_to_cam @ object_points_3d.T).T + t_cad_to_cam
    
    # Step 4: Transform from camera frame to robot base frame
    detected_points = []
    for i, (point_cam, point_2d) in enumerate(zip(cad_points_cam, image_points_2d)):
        point_cam_homo = np.append(point_cam, 1)
        point_base = transform_cameraframe2robotbase(
            point_cam_homo, current_state[:3], current_state[3:])
        
        detected_points.append({
            'pixel': tuple(point_2d.astype(int)),
            'camera_3d': point_cam.tolist(),
            'base_3d': point_base,
            'index': i,
            'cad_3d': object_points_3d[i].tolist()
        })
        
        print(f"   Point {i+1}: CAD {object_points_3d[i]} -> Camera {point_cam} -> Base {point_base}")
    
    return detected_points


def identify_left_upper_and_right_below(points_3d):
    """
    Identify left-upper and right-below points from 4 points.
    
    Args:
        points_3d: List of 4 points, each with 'base_3d' key
    
    Returns:
        p0 (left-upper), p1 (right-below) as numpy arrays
    """
    points = np.array([p['base_3d'] for p in points_3d])
    
    # Project points onto x-y plane to find left-upper and right-below
    # Left-upper: minimum x, maximum y (in typical robot frame)
    # Right-below: maximum x, minimum y
    
    xy_points = points[:, :2]  # x, y coordinates
    
    # Find left-upper (min x, max y)
    # Use a combined metric: minimize (x - min_x) and maximize (y - min_y)
    x_min = np.min(xy_points[:, 0])
    y_max = np.max(xy_points[:, 1])
    
    # Score: distance from ideal left-upper position
    scores_left_upper = np.abs(xy_points[:, 0] - x_min) + np.abs(xy_points[:, 1] - y_max)
    idx_left_upper = np.argmin(scores_left_upper)
    
    # Find right-below (max x, min y)
    x_max = np.max(xy_points[:, 0])
    y_min = np.min(xy_points[:, 1])
    scores_right_below = np.abs(xy_points[:, 0] - x_max) + np.abs(xy_points[:, 1] - y_min)
    idx_right_below = np.argmin(scores_right_below)
    
    p0 = points[idx_left_upper]
    p1 = points[idx_right_below]
    
    print(f"\n📍 Identified points:")
    print(f"   P0 (left-upper): [{p0[0]:.4f}, {p0[1]:.4f}, {p0[2]:.4f}]")
    print(f"   P1 (right-below): [{p1[0]:.4f}, {p1[1]:.4f}, {p1[2]:.4f}]")
    
    return p0, p1


def calculate_gripper_pose(p0, p1, surface_normal=None):
    """
    Calculate gripper pose from two points, similar to AprilTag approach.
    
    Args:
        p0: Left-upper point (3D numpy array)
        p1: Right-below point (3D numpy array)
        surface_normal: Optional surface normal vector
    
    Returns:
        Dictionary with gripper pose information
    """
    # 3D direction vector from p0 to p1 (finger-to-finger direction)
    direction_3d = p1 - p0
    line_length = np.linalg.norm(direction_3d)
    
    if line_length < 1e-6:
        raise ValueError("Two points are too close together")
    
    direction_unit_3d = direction_3d / line_length
    
    # Determine gripper z-axis
    if surface_normal is not None:
        avg_normal = surface_normal.copy()
        avg_normal = avg_normal / np.linalg.norm(avg_normal)
        z_gripper_proj = avg_normal - np.dot(avg_normal, direction_unit_3d) * direction_unit_3d
        z_gripper_norm = np.linalg.norm(z_gripper_proj)
        if z_gripper_norm > 1e-6:
            z_gripper = z_gripper_proj / z_gripper_norm
            if z_gripper[2] > 0:
                z_gripper = -z_gripper
        else:
            z_world = np.array([0.0, 0.0, -1.0])
            z_gripper_proj = z_world - np.dot(z_world, direction_unit_3d) * direction_unit_3d
            z_gripper = z_gripper_proj / np.linalg.norm(z_gripper_proj)
    else:
        z_world = np.array([0.0, 0.0, -1.0])
        z_gripper_proj = z_world - np.dot(z_world, direction_unit_3d) * direction_unit_3d
        z_gripper_norm = np.linalg.norm(z_gripper_proj)
        if z_gripper_norm < 1e-6:
            y_world = np.array([0.0, 1.0, 0.0])
            z_gripper = np.cross(direction_unit_3d, y_world)
            z_gripper = z_gripper / np.linalg.norm(z_gripper)
        else:
            z_gripper = z_gripper_proj / z_gripper_norm
    
    # Build gripper frame
    x_gripper = direction_unit_3d
    y_gripper = np.cross(z_gripper, x_gripper)
    y_gripper = y_gripper / np.linalg.norm(y_gripper)
    
    # Build rotation matrix
    rotation_matrix = np.column_stack([x_gripper, y_gripper, z_gripper])
    rotation = R.from_matrix(rotation_matrix)
    quaternion = rotation.as_quat()
    
    # Calculate midpoint and EE position
    midpoint = (p0 + p1) / 2.0
    if surface_normal is not None:
        surface_normal_norm = surface_normal / np.linalg.norm(surface_normal)
        if surface_normal_norm[2] < 0:
            surface_normal_norm = -surface_normal_norm
    else:
        surface_normal_norm = np.array([0.0, 0.0, 1.0])
    
    height_offset = 0.05  # 5 cm
    ee_position = midpoint + surface_normal_norm * height_offset
    
    return {
        'p0': p0,
        'p1': p1,
        'direction_3d': direction_3d,
        'direction_unit_3d': direction_unit_3d,
        'line_length': line_length,
        'quaternion': quaternion,
        'rotation_matrix': rotation_matrix,
        'ee_position': ee_position,
        'midpoint': midpoint,
        'surface_normal': surface_normal_norm
    }


if __name__ == '__main__':
    try:
        rospy.init_node('cad_point_grasp', anonymous=True)
        
        print("⏳ Initializing arm client...")
        ArmManager.register("ArmInterface")
        manager = ArmManager(address=(NUC_HOSTNAME, ARM_RPC_PORT), authkey=RPC_AUTHKEY)
        manager.connect()
        arm_interface = manager.ArmInterface()
        
        # Get CAD file path
        cad_file_path = '/home/niagara/detachable-sensors/assets/attachment_ring.obj'
        if cad_file_path is None:
            print("Please provide CAD file path via ROS param ~cad_file")
            print("Example: rosrun ... grasp_cad_points.py _cad_file:=/path/to/model.ply")
            sys.exit(1)
        
        if not os.path.exists(cad_file_path):
            print(f"❌ CAD file not found: {cad_file_path}")
            sys.exit(1)
        
        # Get scale factor from ROS param if available
        cad_scale = rospy.get_param("~cad_scale", None)
        
        # Step 1: Select 4 points in CAD model
        print("\n" + "="*60)
        print("STEP 1: Select 4 points in CAD model")
        print("="*60)
        cad_points_3d = select_points_in_cad_model(cad_file_path, scale_factor=cad_scale)
        
        # Step 2: Initialize camera and get current robot state
        print("\n" + "="*60)
        print("STEP 2: Initialize camera and get robot state")
        print("="*60)
        camera_app = RosCameraApp(interactive_mode=False)
        time.sleep(2)  # Wait for camera to initialize
        
        current_state = arm_interface.get_state()['ee_pos']
        print(f'Current robot state: {current_state}')
        
        # Step 3: Find points in camera image
        print("\n" + "="*60)
        print("STEP 3: Find CAD points in camera image")
        print("="*60)
        detected_points = find_points_in_image(cad_points_3d, camera_app, current_state)
        
        # Step 4: Identify left-upper and right-below points
        print("\n" + "="*60)
        print("STEP 4: Identify left-upper and right-below points")
        print("="*60)
        p0, p1 = identify_left_upper_and_right_below(detected_points)
        
        # Step 5: Calculate gripper pose
        print("\n" + "="*60)
        print("STEP 5: Calculate gripper pose")
        print("="*60)
        
        # Calculate surface normal from CAD points (fit plane to 4 points)
        cad_points_array = np.array([p['base_3d'] for p in detected_points])
        centroid = cad_points_array.mean(axis=0)
        centered = cad_points_array - centroid
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        surface_normal = Vt[-1, :]  # Normal to plane
        surface_normal = surface_normal / np.linalg.norm(surface_normal)
        
        gripper_pose = calculate_gripper_pose(p0, p1, surface_normal)
        
        print(f"\n  Gripper Frame:")
        print(f"    P0 (left-upper): [{gripper_pose['p0'][0]:.4f}, {gripper_pose['p0'][1]:.4f}, {gripper_pose['p0'][2]:.4f}]")
        print(f"    P1 (right-below): [{gripper_pose['p1'][0]:.4f}, {gripper_pose['p1'][1]:.4f}, {gripper_pose['p1'][2]:.4f}]")
        print(f"    Finger-to-finger distance: {gripper_pose['line_length']:.4f} m")
        print(f"    EE position: [{gripper_pose['ee_position'][0]:.4f}, {gripper_pose['ee_position'][1]:.4f}, {gripper_pose['ee_position'][2]:.4f}]")
        print(f"    Quaternion [x, y, z, w]: [{gripper_pose['quaternion'][0]:.6f}, {gripper_pose['quaternion'][1]:.6f}, {gripper_pose['quaternion'][2]:.6f}, {gripper_pose['quaternion'][3]:.6f}]")
        print("="*60 + "\n")
        
        # Step 6: Move robot to calculated pose
        print("🤖 Moving robot to calculated pose...")
        # arm_interface.set_ee_pose(gripper_pose['ee_position'], gripper_pose['quaternion'])
        print(f"Gripper pose: {gripper_pose}")

        print("✅ Done!")
        
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
