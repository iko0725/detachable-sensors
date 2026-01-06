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

# AprilTag library
try:
    import apriltag
    HAS_APRILTAG = True
except ImportError:
    HAS_APRILTAG = False
    print("WARNING: apriltag library not found. Install with: pip install apriltag")

# Optional, but handy for robust projection math
try:
    from image_geometry import PinholeCameraModel
    HAS_IG = True
except Exception:
    HAS_IG = False
from arm_interface import ArmInterface, ArmManager, NUC_HOSTNAME, ARM_RPC_PORT, RPC_AUTHKEY

manual_marker_size = 0.039  # Default marker size in meters (adjust to your AprilTag size)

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


class AprilTagRobotTransform:
    def __init__(self, marker_size=None, tag_family='tag36h11'):
        """
        Initialize AprilTag detector for robot transformation
        
        Args:
            marker_size: Size of the AprilTag in meters (default from manual_marker_size)
            tag_family: AprilTag family to detect ('tag36h11', 'tag25h9', 'tag16h5', etc.)
        """
        # Initialize ROS node
        rospy.init_node('apriltag_robot_transform', anonymous=True)
        
        if not HAS_APRILTAG:
            rospy.logfatal("apriltag library not installed! Install with: pip install apriltag")
            sys.exit(1)
        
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

        # Initialize AprilTag detector
        # Marker size can be set via ROS param (~marker_size) or passed here
        # Default is 0.039m (3.9cm) - adjust to match your actual marker size
        # Tag family options: 'tag36h11' (recommended), 'tag25h9', 'tag16h5'
        node = AprilTagRobotTransform(marker_size=manual_marker_size, tag_family='tag36h11')
        time.sleep(1)
        current_state = arm_interface.get_state()['ee_pos']
        
        # Detect AprilTag markers with pose estimation (more accurate than depth-based)
        all_detected_tags, _ = node.detect_apriltag(estimate_pose=True)

        print(all_detected_tags)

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
                    robot_pt = transform_slam2robotframe(corner_cam_homo, current_state[:3], current_state[3:])
                    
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
            
        print(f"AprilTag corners in base frame: {len(corner_points_in_base)}")

        # Calculate gripper orientation from two corners of a single AprilTag marker
        # Assumptions:
        # 1. Top-left corner (p0) and bottom-right corner (p1) define gripper finger positions
        # 2. The corner-to-corner direction gives us one gripper axis (x or y)
        # 3. The gripper z-axis is perpendicular to the marker plane (pointing toward/away from marker)
        # 4. For Kinova Robotiq gripper: x-axis along finger opening, z-axis pointing down
        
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
                # Use the single marker's normal orientation
                if marker_data[0]['normal_base'] is not None:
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
                print("Gripper Orientation Analysis (from single AprilTag marker corners):")
                print(f"  Corner 1 - Top-Left (Point 0): [{p0[0]:.4f}, {p0[1]:.4f}, {p0[2]:.4f}]")
                print(f"  Corner 2 - Bottom-Right (Point 1): [{p1[0]:.4f}, {p1[1]:.4f}, {p1[2]:.4f}]")
                print(f"  Finger-to-finger vector: [{dx:.4f}, {dy:.4f}, {dz:.4f}]")
                print(f"  Gripper opening width: {line_length:.4f} m")
                print(f"\n  Gripper Frame Axes (in base frame):")
                print(f"    x-axis (finger-to-finger): [{x_gripper[0]:.4f}, {x_gripper[1]:.4f}, {x_gripper[2]:.4f}]")
                print(f"    y-axis: [{y_gripper[0]:.4f}, {y_gripper[1]:.4f}, {y_gripper[2]:.4f}]")
                print(f"    z-axis (pointing down): [{z_gripper[0]:.4f}, {z_gripper[1]:.4f}, {z_gripper[2]:.4f}]")
                
                # Show marker normal if available
                if marker_data[0]['normal_base'] is not None:
                    print(f"\n  Marker Normal (in base frame):")
                    print(f"    Marker {marker_data[0]['id']} normal: [{marker_data[0]['normal_base'][0]:.4f}, {marker_data[0]['normal_base'][1]:.4f}, {marker_data[0]['normal_base'][2]:.4f}]")
                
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
                height_offset = 0.1  # 10 cm in meters
                ee_position = midpoint + surface_normal * height_offset
                
                print(f"\n  End Effector Position Calculation:")
                print(f"    Midpoint between markers: [{midpoint[0]:.4f}, {midpoint[1]:.4f}, {midpoint[2]:.4f}]")
                print(f"    Surface normal: [{surface_normal[0]:.4f}, {surface_normal[1]:.4f}, {surface_normal[2]:.4f}]")
                print(f"    Height offset: {height_offset:.3f} m (10 cm)")
                print(f"    Calculated EE position: [{ee_position[0]:.4f}, {ee_position[1]:.4f}, {ee_position[2]:.4f}]")
                print("="*60 + "\n")
                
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
            print(f"Warning: Expected 2 corner points, got {len(corner_points_in_base)}")
            line_orientation = None
            
    except rospy.ROSInterruptException:
        pass

