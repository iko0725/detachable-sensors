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

manual_marker_size = 0.039
def transform_slam2robotframe(trans_array, current_cartesian_pos, current_cartesian_ori):
    # trans_array = np.array([-0.2, 0.084, 0.68, 1])
    # rotation_matrix = R.from_quat([ 0.7332276284781932, 0.6445150550241504,  0.16954235816443167, -0.13502954295821645]).as_matrix()
    # ee_position = np.array([0.05, 0.50, 0.46])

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
    # camera_rotation = R.from_quat([0.337988242767108, 0.558434565447377, 0.00036874676208723884, 0.757571546383988]).as_matrix()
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
        # If 0.0, auto-detect by encoding (16UC1=>0.001 m/mm, 32FC1=>1.0 m)

        self.bridge = CvBridge()
        self.caminfo_msg = None

        # Camera model + readiness flag (fix for .initialized() not existing)
        self.cam_model = PinholeCameraModel() if HAS_IG else None
        self.cam_model_ready = False

        self.interactive_mode = interactive_mode

        # Shared frame buffers
        self.lock = threading.Lock()
        self.color = None       # np.uint8 BGR
        self.depth = None       # float32 meters
        self.encoding_depth = None
        self.last_stamp = None

        # UI state
        self.points_2d = []
        self.points_3d = []
        self.trajectory = []
        self.trajectory_generated = False

        # Set up subscribers with approx time sync
        color_sub = message_filters.Subscriber(self.color_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        info_sub  = message_filters.Subscriber(self.info_topic,  CameraInfo)
        ats = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub, info_sub], queue_size=self.queue_size, slop=self.slop)
        ats.registerCallback(self.sync_cb)

        # OpenCV window + mouse
        if self.interactive_mode:
            os.makedirs(self.save_dir, exist_ok=True)
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(self.window_name, self.on_mouse)

        rospy.loginfo("ROS camera app initialized.")
        rospy.loginfo("Subscribed:\n  color: %s\n  depth: %s\n  info : %s",
                      self.color_topic, self.depth_topic, self.info_topic)

    # ---------- Helpers ----------
    def now_str(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def depth_scale(self, encoding):
        if float(self.depth_scale_override) > 0:
            return float(self.depth_scale_override)
        # Realsense-ROS commonly publishes:
        # - 16UC1 in millimeters
        # - 32FC1 in meters
        return 0.001 if encoding == "16UC1" else 1.0

    def sync_cb(self, color_msg, depth_msg, info_msg):
        try:
            color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")

            # Keep original depth encoding to decide scale
            self.encoding_depth = depth_msg.encoding

            if depth_msg.encoding == "16UC1":
                depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                depth_m = depth_raw.astype(np.float32) * self.depth_scale("16UC1")  # mm -> m
            elif depth_msg.encoding in ("32FC1", "TYPE_32FC1"):
                depth_m = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                if depth_m.dtype != np.float32:
                    depth_m = depth_m.astype(np.float32)
            else:
                # Fallback: try convert, assume meters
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

    def intrinsics_from_info(self):
        if self.caminfo_msg is None:
            return None
        K = self.caminfo_msg.K  # row-major
        fx, fy = K[0], K[4]
        cx, cy = K[2], K[5]
        return fx, fy, cx, cy

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        with self.lock:
            if self.color is None or self.depth is None or self.caminfo_msg is None:
                print("No frames yet.")
                return
            h, w = self.depth.shape
            if not (0 <= x < w and 0 <= y < h):
                print("Click out of bounds.")
                return

            # Record click
            if len(self.points_2d) < 2:
                self.points_2d.append((x, y))
                print(f"Point {len(self.points_2d)} selected at ({x}, {y})")
                self.trajectory = []
                self.trajectory_generated = False

                # Save snapshots around click
                ts = self.now_str()
                cv2.imwrite(os.path.join(self.save_dir, f"point_{len(self.points_2d)}_color_{ts}.jpg"), self.color)
                self.save_depth_png(os.path.join(self.save_dir, f"point_{len(self.points_2d)}_depth_{ts}.png"), self.depth)
                self.save_depth_values(self.depth, os.path.join(self.save_dir, f"point_{len(self.points_2d)}_depth_stats_{ts}.txt"), x, y)
                self.save_pointcloud(self.color, self.depth, os.path.join(self.save_dir, f"point_{len(self.points_2d)}_cloud_{ts}.npy"))

    # ---------- Core math ----------
    def pixel_to_3d(self, u, v):
        """Return (X,Y,Z) in camera frame (meters) using depth at (u,v).
           Uses either image_geometry (preferred) or manual intrinsics.
        """
        with self.lock:
            depth = None if self.depth is None else self.depth.copy()
            caminfo = self.caminfo_msg

        if depth is None or caminfo is None:
            return None, "No depth or intrinsics."

        h, w = depth.shape
        if not (0 <= u < w and 0 <= v < h):
            return None, "Pixel out of bounds."

        Z = float(depth[v, u])  # meters
        if not np.isfinite(Z) or Z <= 0:
            return None, "No valid depth here."

        if HAS_IG and self.cam_model_ready:
            # projectPixelTo3dRay returns a ray; normalize to unit length then scale by Z
            try:
                ray = self.cam_model.projectPixelTo3dRay((u, v))
                ray = np.array(ray, dtype=np.float32)
                n = np.linalg.norm(ray)
                if n > 0:
                    ray /= n
                XYZ = ray * Z
                return XYZ.tolist(), "Success"
            except Exception as e:
                # Fall back to manual intrinsics
                pass

        intr = self.intrinsics_from_info()
        if intr is None:
            return None, "No intrinsics."
        fx, fy, cx, cy = intr
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        return [X, Y, Z], "Success"


class ArucoRobotTransform:
    def __init__(self, marker_size=None):
        # Initialize ROS node
        rospy.init_node('aruco_robot_transform', anonymous=True)
        
        self.app = RosCameraApp(interactive_mode=False) 

        # CV Bridge for converting ROS images to OpenCV
        self.bridge = CvBridge()
        
        # ArUco detector setup
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        
        # Marker size in meters (can be set via ROS param or constructor arg)
        # Default: 5cm (0.05m), adjust to match your actual marker size
        self.marker_size = marker_size if marker_size is not None else rospy.get_param("~marker_size", manual_marker_size)
        rospy.loginfo(f"ArUco marker size set to {self.marker_size} meters")


        # Transformation setup
        self.T_ee_to_base = np.array([
            [5.12854183e-02, -9.98680944e-01, -2.48548240e-03, 0.36106130480766296],
            [-9.98683994e-01, -5.12859880e-02,  1.65962525e-04, 0.2441476434469223],
            [-2.93214032e-04,  2.47370004e-03, -9.99996897e-01, 0.5336148738861084],
            [0, 0, 0, 1]
        ])
        
        # Load camera to EE transformation
        pose_file = '/home/rss/grooming_ws/camera_pose_ee_spraying.json'
        if os.path.exists(pose_file):
            with open(pose_file, 'r') as f:
                data = json.load(f)
                camera_pose_ee = data['camera_pose_ee']
                self.transformer = CameraToRobotTransformer(camera_pose_ee)
                rospy.loginfo(f"Camera to EE pose loaded: {camera_pose_ee}")
        else:
            rospy.logerr(f"Camera pose file not found: {pose_file}")
            self.transformer = None
        
        rospy.loginfo("ArUco Robot Transform Node initialized")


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
    
    def detect_aruco(self, estimate_pose=True):
        """Detect ArUco markers in the image and return their centers and optionally poses
        
        Args:
            estimate_pose: If True, estimate 3D pose using known marker size (more accurate)
        
        Returns:
            all_detected_aruco: List of dicts with marker info including 'pose' if estimate_pose=True
            image: Image with markers drawn
        """

        image = self.app.color.copy()
        depth = self.app.depth.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect ArUco markers
        corners, ids, rejected = self.detector.detectMarkers(gray)
        
        all_detected_aruco = []
        
        print(f"Detected {0 if ids is None else len(ids)} ArUco markers")
        
        if ids is not None and len(ids) > 0:
            # Draw detected markers
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            
            # Estimate pose if requested and camera info is available
            rvecs, tvecs = None, None
            if estimate_pose:
                camera_matrix, dist_coeffs = self.get_camera_matrix()
                if camera_matrix is not None:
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
                        
                        rvecs = []
                        tvecs = []
                        
                        # Estimate pose for each detected marker
                        for i, corner in enumerate(corners):
                            # corner[0] is the 4 corners in image coordinates
                            img_points = corner[0].astype(np.float32)
                            
                            # Use solvePnP to estimate pose
                            success, rvec, tvec = cv2.solvePnP(
                                obj_points, img_points, camera_matrix, dist_coeffs,
                                flags=cv2.SOLVEPNP_ITERATIVE
                            )
                            
                            if success:
                                rvecs.append(rvec)
                                tvecs.append(tvec)
                                
                                # Draw pose axes for visualization
                                cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, 
                                                rvec, tvec, self.marker_size * 0.5)
                            else:
                                rvecs.append(None)
                                tvecs.append(None)
                                
                    except Exception as e:
                        rospy.logwarn(f"Pose estimation failed: {e}")
                        rvecs, tvecs = None, None
                        estimate_pose = False
            
            for i, corner in enumerate(corners):
                # Calculate center of the marker
                center_x = int(np.mean(corner[0][:, 0]))
                center_y = int(np.mean(corner[0][:, 1]))
                
                # Draw center point
                cv2.circle(image, (center_x, center_y), 5, (0, 255, 0), -1)
                
                # Add text with marker ID
                cv2.putText(
                    image, f"ID: {ids[i][0]}", 
                    (center_x + 10, center_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )
                
                marker_info = {
                    'id': ids[i][0],
                    'center_px': (center_x, center_y),
                    'corners': corner[0]
                }
                
                # Add pose information if available
                if estimate_pose and rvecs is not None and tvecs is not None and i < len(rvecs):
                    if rvecs[i] is not None and tvecs[i] is not None:
                        # tvec is the translation vector (marker center in camera frame)
                        # rvec is the rotation vector
                        tvec = tvecs[i].flatten()
                        rvec = rvecs[i].flatten()
                        marker_info['pose_camera'] = {
                            'translation': tvec.tolist(),  # [x, y, z] in camera frame
                            'rotation_vec': rvec.tolist(),  # rotation vector
                            'rotation_matrix': cv2.Rodrigues(rvec)[0].tolist()  # 3x3 rotation matrix
                        }
                        print(f"ArUco ID {ids[i][0]} pose in camera frame: t={tvec}, r={rvec}")
                
                all_detected_aruco.append(marker_info)
                
                print(f"Detected ArUco ID {ids[i][0]} at pixel ({center_x}, {center_y})")
        
        return all_detected_aruco, image
      
    def transform_to_robot_frame(self, cam_pt):
        """Transform camera point to robot base frame"""
        if self.transformer is None:
            rospy.logwarn("Transformer not initialized")
            return None
        
        # Transform camera point to robot frame using the transformer
        robot_pt = self.transformer.transform_camera_to_robot_frame(cam_pt)
        return robot_pt  # Return only x, y, z (not homogeneous)


if __name__ == '__main__':
    try:


        print("⏳ Initializing modified arm client...")
        
        # Register and connect
        ArmManager.register("ArmInterface")
        manager = ArmManager(address=(NUC_HOSTNAME, ARM_RPC_PORT), authkey=RPC_AUTHKEY)
        manager.connect()
        arm_interface = manager.ArmInterface()

        # user = input("Press y to move to ArUco position...")
        # if user == "y":
        #     base_gripper_amount = 0.2
        #     arm_interface.set_gripper(base_gripper_amount)
        #     for i in range(20):
        #         arm_interface.set_gripper(base_gripper_amount + 0.01 * i)
        #     user = input("Press y to move to ArUco position...")
        #     if user == "y":
        #         current_state= arm_interface.get_state()['ee_pos']
        #         current_position = current_state[:3]
        #         current_quaternion = current_state[3:]
        #         desired_position = current_position.copy()
        #         desired_position[2] = desired_position[2] + 0.1
        #         arm_interface.set_ee_pose(desired_position, current_quaternion)
        #         base_gripper_amount = 0.4
        #         arm_interface.set_gripper(base_gripper_amount)
        #         for i in range(5):
        #             arm_interface.set_gripper(base_gripper_amount + 0.01 * i)

        # exit()

        # Initialize ArUco detector
        # Marker size can be set via ROS param (~marker_size) or passed here
        # Default is 0.05m (5cm) - adjust to match your actual marker size
        node = ArucoRobotTransform(marker_size=manual_marker_size)  # Or use None to use ROS param
        time.sleep(1)
        current_state = arm_interface.get_state()['ee_pos']
        
        # Detect ArUco markers with pose estimation (more accurate than depth-based)
        all_detected_aruco, _ = node.detect_aruco(estimate_pose=True)

        print(all_detected_aruco)

        # Method 1: Use pose estimation (RECOMMENDED - more accurate)
        # Collect both positions and orientations of markers in robot base frame
        marker_data = []  # List of dicts with position, orientation, and ID
        center_points_in_base = []
        
        for marker in all_detected_aruco:
            if 'pose_camera' in marker:
                # Use pose estimation result (more accurate, uses all 4 corners)
                cam_pt = np.array(marker['pose_camera']['translation'])  # Marker center in camera frame [x, y, z]
                cam_pt_homo = np.append(cam_pt, 1)  # Convert to homogeneous coord [x, y, z, 1]
                robot_pt = transform_slam2robotframe(cam_pt_homo, current_state[:3], current_state[3:])
                center_points_in_base.append(robot_pt)
                
                # Also get marker orientation in robot base frame
                # Marker rotation matrix in camera frame
                R_marker_cam = np.array(marker['pose_camera']['rotation_matrix'])
                
                # Transform marker orientation to robot base frame
                # First, get camera to base transformation
                ee_rot = R.from_quat(current_state[3:]).as_matrix()
                ee_pos = np.array(current_state[:3])
                T_ee_to_base = np.eye(4)
                T_ee_to_base[:3, :3] = ee_rot
                T_ee_to_base[:3, 3] = ee_pos
                
                # Camera to EE transformation (from transform_slam2robotframe)
                camera_rotation = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
                T_camera_to_ee = np.eye(4)
                T_camera_to_ee[:3, :3] = camera_rotation
                T_camera_to_ee[:3, 3] = np.array([0.024, 0.06, -0.132])
                
                T_camera_to_base = T_ee_to_base @ T_camera_to_ee
                R_camera_to_base = T_camera_to_base[:3, :3]
                
                # Marker orientation in base frame
                R_marker_base = R_camera_to_base @ R_marker_cam
                
                marker_data.append({
                    'id': marker['id'],
                    'position': robot_pt,
                    'orientation_camera': R_marker_cam,
                    'orientation_base': R_marker_base,
                    'normal_base': R_marker_base[:, 2]  # z-axis of marker (normal to marker plane)
                })
                
                print(f"ArUco ID {marker['id']} (pose-based) -> Camera 3D {cam_pt} -> Robot 3D {robot_pt}")
            else:
                # Fallback to depth-based method if pose estimation failed
                center_px = marker['center_px']
                cam_pt, msg = node.app.pixel_to_3d(int(center_px[0]), int(center_px[1]))
                if cam_pt is not None:
                    cam_pt_homo = np.append(np.array(cam_pt), 1)
                    robot_pt = transform_slam2robotframe(cam_pt_homo, current_state[:3], current_state[3:])
                    center_points_in_base.append(robot_pt)
                    marker_data.append({
                        'id': marker['id'],
                        'position': robot_pt,
                        'orientation_base': None,
                        'normal_base': None
                    })
                    print(f"ArUco ID {marker['id']} (depth-based) -> Camera 3D {cam_pt} -> Robot 3D {robot_pt}")
        print(f"ArUco centers in base frame: {len(center_points_in_base)}")

        # Calculate gripper orientation from two ArUco markers
        # Assumptions:
        # 1. One gripper finger is on each ArUco marker
        # 2. The finger-to-finger direction gives us one gripper axis (x or y)
        # 3. The gripper z-axis is perpendicular to the marker planes (pointing toward/away from markers)
        # 4. For Kinova Robotiq gripper: x-axis along finger opening, z-axis pointing down
        
        if len(center_points_in_base) == 2 and len(marker_data) == 2:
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
                
                # Determine gripper z-axis from marker normals
                # If both markers have orientations, use average of their normals
                # Otherwise, use world z-axis constraint
                if marker_data[0]['normal_base'] is not None and marker_data[1]['normal_base'] is not None:
                    # Average the two marker normals (gripper z should be perpendicular to marker planes)
                    normal0 = marker_data[0]['normal_base']
                    normal1 = marker_data[1]['normal_base']
                    # Average and normalize
                    avg_normal = (normal0 + normal1) / 2.0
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
                else:
                    # No marker orientations available, use world z-axis constraint
                    z_world = np.array([0.0, 0.0, -1.0])  # Pointing down for Robotiq gripper
                    z_gripper_proj = z_world - np.dot(z_world, direction_unit_3d) * direction_unit_3d
                    z_gripper_norm = np.linalg.norm(z_gripper_proj)
                    if z_gripper_norm < 1e-6:
                        # Line is vertical, use y-axis from world frame
                        y_world = np.array([0.0, 1.0, 0.0])
                        z_gripper = np.cross(direction_unit_3d, y_world)
                        z_gripper = z_gripper / np.linalg.norm(z_gripper)
                    else:
                        z_gripper = z_gripper_proj / z_gripper_norm
                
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
                
                print("\n" + "="*60)
                print("Gripper Orientation Analysis (from two ArUco markers):")
                print(f"  Finger 1 (Point 0): [{p0[0]:.4f}, {p0[1]:.4f}, {p0[2]:.4f}]")
                print(f"  Finger 2 (Point 1): [{p1[0]:.4f}, {p1[1]:.4f}, {p1[2]:.4f}]")
                print(f"  Finger-to-finger vector: [{dx:.4f}, {dy:.4f}, {dz:.4f}]")
                print(f"  Gripper opening width: {line_length:.4f} m")
                print(f"\n  Gripper Frame Axes (in base frame):")
                print(f"    x-axis (finger-to-finger): [{x_gripper[0]:.4f}, {x_gripper[1]:.4f}, {x_gripper[2]:.4f}]")
                print(f"    y-axis: [{y_gripper[0]:.4f}, {y_gripper[1]:.4f}, {y_gripper[2]:.4f}]")
                print(f"    z-axis (pointing down): [{z_gripper[0]:.4f}, {z_gripper[1]:.4f}, {z_gripper[2]:.4f}]")
                
                # Show marker normals if available
                if marker_data[0]['normal_base'] is not None and marker_data[1]['normal_base'] is not None:
                    print(f"\n  Marker Normals (in base frame):")
                    print(f"    Marker {marker_data[0]['id']} normal: [{marker_data[0]['normal_base'][0]:.4f}, {marker_data[0]['normal_base'][1]:.4f}, {marker_data[0]['normal_base'][2]:.4f}]")
                    print(f"    Marker {marker_data[1]['id']} normal: [{marker_data[1]['normal_base'][0]:.4f}, {marker_data[1]['normal_base'][1]:.4f}, {marker_data[1]['normal_base'][2]:.4f}]")
                
                print(f"\n  Angles:")
                print(f"    Yaw (x-y plane): {yaw_rad:.4f} rad ({yaw_deg:.2f} degrees)")
                print(f"    Pitch (elevation): {pitch_rad:.4f} rad ({pitch_deg:.2f} degrees)")
                print(f"    Euler angles (zyx): yaw={euler_zyx[0]:.4f}, pitch={euler_zyx[1]:.4f}, roll={euler_zyx[2]:.4f}")
                print(f"    Gripper Cartesian Orientation (Quaternion [x, y, z, w]):")
                print(f"    Calculated: [{quaternion[0]:.6f}, {quaternion[1]:.6f}, {quaternion[2]:.6f}, {quaternion[3]:.6f}]")
                
                # Compare with ground truth
                ground_truth_quat = np.array(current_state[3:])
                ground_truth_quat_norm = ground_truth_quat / np.linalg.norm(ground_truth_quat)
                print(f"    Ground Truth: [{ground_truth_quat_norm[0]:.6f}, {ground_truth_quat_norm[1]:.6f}, {ground_truth_quat_norm[2]:.6f}, {ground_truth_quat_norm[3]:.6f}]")
                
                # Calculate difference (accounting for quaternion double cover: q and -q are equivalent)
                diff1 = np.abs(quaternion - ground_truth_quat_norm)
                diff2 = np.abs(quaternion + ground_truth_quat_norm)  # Try negative quaternion
                min_diff = np.minimum(diff1, diff2)
                max_diff = np.max(min_diff)
                print(f"    Max difference: {max_diff:.6f}")
                
                # Try different axis conventions to see which matches better
                # Convention explanation:
                # - "x=finger": x-axis aligns with finger-to-finger direction (line between ArUco markers)
                # - "y=finger": y-axis aligns with finger-to-finger direction
                # - "z=down": z-axis points downward (negative z in world frame)
                # - "z=up": z-axis points upward (positive z in world frame)
                # - "-x" or "-y": axis direction is reversed
                print(f"\n  Trying different axis conventions:")
                print(f"    (x=finger means x-axis along finger opening, z=down means z-axis points down)")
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
                        print(f"      {conv_name}: diff={conv_diff:.6f}")
                    except:
                        pass
                
                print(f"    Best match: {best_match_name} (diff={best_match_diff:.6f})")
                
                # Use the best matching quaternion if it's significantly better
                if best_match_diff < max_diff - 0.01:  # If improvement is significant
                    quaternion = best_match_quat
                    print(f"    Using best match quaternion instead of initial calculation")
                
                # Calculate end effector position: 10 cm above the marker surfaces
                # Step 1: Calculate midpoint between the two markers
                midpoint = (p0 + p1) / 2.0
                
                # Step 2: Get the surface normal (average of marker normals, pointing away from surface)
                if marker_data[0]['normal_base'] is not None and marker_data[1]['normal_base'] is not None:
                    # Average the marker normals
                    normal0 = marker_data[0]['normal_base']
                    normal1 = marker_data[1]['normal_base']
                    surface_normal = (normal0 + normal1) / 2.0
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
                height_offset = 0.1  # 10 cm in meters
                ee_position = midpoint + surface_normal * height_offset
                
                print(f"\n  End Effector Position Calculation:")
                print(f"    Midpoint between markers: [{midpoint[0]:.4f}, {midpoint[1]:.4f}, {midpoint[2]:.4f}]")
                print(f"    Surface normal: [{surface_normal[0]:.4f}, {surface_normal[1]:.4f}, {surface_normal[2]:.4f}]")
                print(f"    Height offset: {height_offset:.3f} m (10 cm)")
                print(f"    Calculated EE position: [{ee_position[0]:.4f}, {ee_position[1]:.4f}, {ee_position[2]:.4f}]")
                print("="*60 + "\n")
                
                # fake_orientation = np.array([0.707, 0.707, 0, 0])
                # Set end effector pose (position and orientation)
                arm_interface.set_ee_pose(ee_position, quaternion) # quaternion is the best match quaternion
                # Store orientation info for later use
                line_orientation = {
                    'direction_3d': direction_3d,  # Full 3D vector [dx, dy, dz]
                    'direction_unit_3d': direction_unit_3d,  # Normalized 3D direction
                    'line_length': line_length,  # Full 3D length (gripper opening width)
                    'point0': p0,  # Finger 1 position
                    'point1': p1,  # Finger 2 position
                    'quaternion': quaternion,  # [x, y, z, w] format - complete gripper orientation (best match)
                    'rotation_matrix': rotation_matrix,  # 3x3 rotation matrix
                    'gripper_x_axis': x_gripper,  # Finger-to-finger direction
                    'gripper_y_axis': y_gripper,  # Gripper y-axis
                    'gripper_z_axis': z_gripper,  # Gripper z-axis (pointing down)
                    'euler_zyx': euler_zyx,  # [yaw, pitch, roll]
                    'yaw_rad': yaw_rad,  # Angle in x-y plane
                    'yaw_deg': yaw_deg,
                    'pitch_rad': pitch_rad,  # Elevation angle
                    'pitch_deg': pitch_deg,
                    'ee_position': ee_position,  # End effector position (10 cm above marker surfaces)
                    'midpoint': midpoint,  # Midpoint between the two markers
                    'surface_normal': surface_normal  # Normal to the marker surface plane
                }
        else:
            print(f"Warning: Expected 2 points, got {len(center_points_in_base)}")
            line_orientation = None
            
    except rospy.ROSInterruptException:
        pass


'''
ArUco ID 0 (pose-based) -> Camera 3D [ 0.05341174 -0.04923358  0.33152489] -> Robot 3D [0.49903269 0.36094363 0.03101502]
ArUco ID 1 (pose-based) -> Camera 3D [ 0.00668382 -0.03729361  0.33303161] -> Robot 3D [0.48788924 0.40783393 0.02867957]
ArUco ID 1 (pose-based) -> Camera 3D [-0.05011916 -0.02456556  0.36601014] -> Robot 3D [0.48663876 0.41338135 0.02089995]
ArUco ID 0 (pose-based) -> Camera 3D [-0.00221054 -0.03615118  0.35899435] -> Robot 3D [0.49701381 0.36531506 0.02868928]
ArUco ID 1 (pose-based) -> Camera 3D [-0.0010433  -0.09091298  0.35702559] -> Robot 3D [0.48996167 0.40939408 0.03356862]
ArUco ID 0 (pose-based) -> Camera 3D [ 0.0440097  -0.10039513  0.34788012] -> Robot 3D [0.4981226  0.3642162  0.04335033]
ArUco ID 1 (pose-based) -> Camera 3D [-0.03775826 -0.03630513  0.25183064] -> Robot 3D [0.49326739 0.41262066 0.04463358]
ArUco ID 0 (pose-based) -> Camera 3D [ 0.00418182 -0.05733277  0.24727489] -> Robot 3D [0.5046178  0.36693361 0.04703109]
ArUco ID 1 (pose-based) -> Camera 3D [ 0.00867439 -0.00619965  0.42597854] -> Robot 3D [0.48537954 0.40788021 0.0079851 ]
ArUco ID 0 (pose-based) -> Camera 3D [ 0.05706674 -0.018583    0.4238512 ] -> Robot 3D [0.49688893 0.35931776 0.01097085]
ArUco ID 1 (pose-based) -> Camera 3D [0.00543826 0.0700502  0.22998303] -> Robot 3D [0.48036588 0.4072214  0.05017683]
ArUco ID 0 (pose-based) -> Camera 3D [0.05043942 0.05806305 0.22887949] -> Robot 3D [0.4916045  0.36205536 0.05210969]
ArUco ID 1 (pose-based) -> Camera 3D [-0.01185774 -0.00104707  0.29832815] -> Robot 3D [0.48397693 0.40928473 0.03621115]
ArUco ID 0 (pose-based) -> Camera 3D [ 0.03406347 -0.01290852  0.29439255] -> Robot 3D [0.49488005 0.36320292 0.04095767]
'''
    #     # Get ArUco center in base frame (using pose estimation if available)
    #     if len(center_points_in_base) > 0:
    #         aruco_center_in_base = center_points_in_base[0]  # Use the first marker's center
    #     else:
    #         # Fallback to depth-based method
    #         all_detected_aruco_pixel = all_detected_aruco[0]['center_px']
    #         cam_pt, msg = node.app.pixel_to_3d(int(all_detected_aruco_pixel[0]), int(all_detected_aruco_pixel[1]))
    #         if cam_pt is not None:
    #             cam_pt_homo = np.append(np.array(cam_pt), 1)
    #             aruco_center_in_base = transform_slam2robotframe(cam_pt_homo, current_state[:3], current_state[3:])
    #         else:
    #             rospy.logerr("Failed to get ArUco center")
    #             aruco_center_in_base = None

    #     # P0, P1, P2, P3: 3D points, shape (3,)
    #     P0, P1, P2, P3 = aruco_corners_in_base[0], aruco_corners_in_base[1], aruco_corners_in_base[2], aruco_corners_in_base[3]  # however you got them

    #     C_top = 0.5 * (P0 + P1)
    #     C_bottom = 0.5 * (P3 + P2)

    #     v = C_bottom - C_top
    #     v_norm = np.linalg.norm(v)

    #     direction = v / v_norm              # unit vector
    #     delta = 0.15 * direction            # move 10 cm

    #     print('Delta position', delta)

        
    #     current_state= arm_interface.get_state()['ee_pos']
    #     print(current_state)

    #     current_position = current_state[:3]
    #     current_quaternion = current_state[3:]
    #     print("Current position:", current_position)
    #     print("Current quaternion:", current_quaternion)
    #     # print("Target position:", target_position)
    #     # position, quaternion = extract_pose_from_transform_matrix(T_ee_to_base)
    #     print("ArUco center in base frame:", aruco_center_in_base)
    #     # arm_interface.set_ee_pose(target_position, current_quaternion)


    #     desired_quaternion = np.array([ -0.4985730725654381, 0.5325910852563499,   0.47328824141188636,   0.49373056190534312])  # Example desired orientation
    #     desired_position = aruco_center_in_base.copy()  # Keep the same position
    #     desired_position[1] = desired_position[1] - 0.13 
    #     desired_position[0] = desired_position[0] + 0.02
    #     desired_position[2] = desired_position[2] - 0.01


    #     user = input("Press y to move to ArUco position...")
    #     if user == "y":
    #         arm_interface.set_ee_pose(desired_position, desired_quaternion)

    #         user = input("Press y to move to ArUco position...")
    #         if user == "y":
    #             current_state= arm_interface.get_state()['ee_pos']
    #             current_position = current_state[:3]
    #             current_quaternion = current_state[3:]
    #             desired_position = current_position.copy()
    #             desired_position[1] = desired_position[1] + 0.12
    #             arm_interface.set_ee_pose(desired_position, current_quaternion)


    #             user = input("Press y to move to ArUco position...")
    #             if user == "y":
    #                 base_gripper_amount = 0.2
    #                 arm_interface.set_gripper(base_gripper_amount)
    #                 for i in range(20):
    #                     arm_interface.set_gripper(base_gripper_amount + 0.01 * i)
    #                 user = input("Press y to move to ArUco position...")
    #                 if user == "y":
    #                     current_state= arm_interface.get_state()['ee_pos']
    #                     current_position = current_state[:3]
    #                     current_quaternion = current_state[3:]
    #                     desired_position = current_position.copy()
    #                     desired_position[2] = desired_position[2] + 0.1
    #                     arm_interface.set_ee_pose(desired_position, current_quaternion)
    #                     base_gripper_amount = 0.4
    #                     arm_interface.set_gripper(base_gripper_amount)
    #                     for i in range(5):
    #                         arm_interface.set_gripper(base_gripper_amount + 0.01 * i)

    #             # user = input("Press y to move to ArUco position...")
    #             # if user == "y":
        
'''
ArUco ID 0 (pose-based) -> Camera 3D [ 0.02664953 -0.03063686  0.22335489] -> Robot 3D [0.54847467 0.48363157 0.02915532]
ArUco ID 1 (pose-based) -> Camera 3D [0.02664522 0.01782953 0.22549773] -> Robot 3D [0.50000865 0.48363557 0.02700429]
ArUco ID 1 (pose-based) -> Camera 3D [0.03479525 0.06689194 0.22580479] -> Robot 3D [0.5016372  0.48412468 0.03217908]
ArUco ID 0 (pose-based) -> Camera 3D [0.0351928  0.01853453 0.22836675] -> Robot 3D [0.54999389 0.48372645 0.02960367]
'''