#!/usr/bin/env python3
import os, cv2, rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

def main():
    rospy.init_node("gst_image_pub")

    port      = rospy.get_param("~port", 5001)
    frame_id  = rospy.get_param("~frame_id", "netcam")
    topic     = rospy.get_param("~topic", "/camera/image_raw")

    # SAME chain that works in gst-launch, but end with appsink
    pipeline = (
        f'udpsrc port={port} buffer-size=5242880 '
        'caps=video/mpegts,systemstream=(boolean)true,packetsize=(int)188 ! '
        'tsparse ! decodebin ! videoconvert ! '
        'appsink drop=true max-buffers=1 sync=false'
    )

    # Use GStreamer backend
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        rospy.logfatal("Failed to open GStreamer pipeline")
        return

    pub = rospy.Publisher(topic, Image, queue_size=1)
    bridge = CvBridge()
    rospy.loginfo(f"Publishing {topic} (bgr8) from UDP:{port}")

    rate = rospy.Rate(120)
    while not rospy.is_shutdown():
        ok, frame = cap.read()
        if not ok:
            rospy.logwarn_throttle(5.0, "No frame from pipeline")
            continue
        msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = frame_id
        pub.publish(msg)
        rate.sleep()

if __name__ == "__main__":
    # helps some ffmpeg builds route via UDP
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;udp")
    main()
