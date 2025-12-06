# Detachable Sensors

## Requirements

- Raspberry Pi (any model with USB 3.0 recommended)
- Intel RealSense camera (D435, D455, etc.)
- Linux workstation with network connectivity
- Both devices on the same network

### Raspberry Pi
- FFmpeg with H.264 support
- V4L2 drivers
- RealSense camera drivers

### Linux Workstation
- FFplay
- Network access to Pi
- Firewall configuration for UDP port (maybe use port 5001)

## Quick Start

### 1. Network Setup

Ensure both devices are on the same network and can communicate:

```bash
# Test connectivity from Pi to workstation
ping <workstation_ip>
```

### 2. Firewall Configuration (Linux Workstation)

```bash
# Check firewall status
sudo ufw status

# Allow UDP port 5001
sudo ufw allow 5001/udp
sudo ufw reload
```

### 3. Test Basic UDP Connectivity

**On Linux workstation:**
```bash
nc -u -l 5001
```

**On Raspberry Pi:**
```bash
echo "hello" | nc -u <workstation_ip> 5001
```

### 4. Start Video Streaming

**On Raspberry Pi:**
```bash
ffmpeg -stats -loglevel info \
  -f v4l2 -framerate 30 -video_size 640x480 -input_format yuyv422 -i /dev/video4 \
  -vf format=yuv420p \
  -c:v libx264 -preset ultrafast -tune zerolatency \
  -x264-params keyint=15:min-keyint=15:scenecut=0:bframes=0 \
  -b:v 2M -maxrate 2M -bufsize 2M \
  -f mpegts "udp://<workstation_ip>:5001?pkt_size=1316"
```

**On Linux workstation:**
```bash
ffplay -fflags nobuffer -flags low_delay -fflags +genpts "udp://@:5001"
```

## Configuration Options

### Video Parameters
- **Resolution**: 640x480 (adjustable)
- **Frame Rate**: 30 fps
- **Bitrate**: 2 Mbps
- **Codec**: H.264 with zerolatency preset

### Network Parameters
- **Protocol**: UDP
- **Port**: 5001 (configurable)
- **Packet Size**: 1316 bytes

## Troubleshooting

### Check RealSense Device
```bash
# Verify RealSense is detected
lsusb | grep Intel
v4l2-ctl --list-devices
```

### Verify Video Device
```bash
# Check available video devices
ls -la /dev/video*
v4l2-ctl -d /dev/video4 --all
```

### Network Debugging
```bash
# Monitor UDP traffic
sudo tcpdump -ni <interface> udp port 5001 -c 10
```

## Alternative Streaming Methods

### Using GStreamer

**Pi (sender):**
```bash
gst-launch-1.0 v4l2src device=/dev/video4 ! \
  video/x-raw,format=YUY2,width=640,height=480,framerate=30/1 ! \
  videoconvert ! x264enc tune=zerolatency ! \
  mpegtsmux ! udpsink host=<workstation_ip> port=5001
```

**Linux workstation (receiver):**
```bash
gst-launch-1.0 udpsrc port=5001 ! \
  tsdemux ! h264parse ! avdec_h264 ! \
  videoconvert ! autovideosink
```

---

### ⚡ **Recommended Method: Fastest, Lowest Latency** (Latest Verified)

This method provides near-zero latency for real-time camera streaming.

#### **Step 1: Start Camera on Raspberry Pi**

```
bash start_camera.bash
```

#### **Step 2: View Stream on Workstation**

You have two options:

**Option A: Direct Video Window (GStreamer)**

For just viewing the video in a popup window:

```bash
gst-launch-1.0 -v udpsrc port=5001 buffer-size=5242880 \
  caps="video/mpegts, systemstream=(boolean)true, packetsize=(int)188" ! \
  tsparse ! decodebin ! videoconvert ! autovideosink sync=false
```

**Option B: Convert to ROS Topics**

For integrating the video with ROS:

```bash
python3 ros_publish_image.py
```

**⚠️ Important:** Run this in your **base system Python environment**, NOT in a conda environment. 

**Reason:** Conda environments typically have OpenCV built without GStreamer support, which is required for receiving the UDP stream.

```bash
# Deactivate any conda if active
conda deactivate

# Then run
python3 ros_publish_image.py
``` 
```

### Mock Sensor as Local Camera Device

You can create a virtual camera device on Linux workstation to treat the streamed data as a local sensor:

**Requirements:**
```bash
sudo apt install -y v4l2loopback-dkms v4l-utils
```

**Setup virtual camera device:**
```bash
sudo modprobe v4l2loopback devices=1 video_nr=20 card_label="netcam" exclusive_caps=1
```

**Stream UDP data to virtual device:**
```bash
ffmpeg -i "udp://@:5001" -f v4l2 -pix_fmt yuv420p /dev/video20
```

**Use as normal camera:**
```bash
ffplay /dev/video20
```

This approach allows you to treat the streamed sensor data as a normal camera device connected to the workstation, enabling you to run sensor launch files and other applications that expect local camera devices.

# Servo Control Modes

There are three ways to control the servos:

## Method 1: Raspberry Pi Keyboard Control (Local)

Control servos directly from the Raspberry Pi using keyboard input.

**On Raspberry Pi:**
```bash
python servo_receiver_udp.py --mode curses
```

**Controls:**
- Use keyboard to control servo positions interactively
- Press 'q' to quit

---

## Method 2: Remote Direct UDP Control

Control servos from your workstation using UDP commands.

**On Raspberry Pi (start receiver first):**
```bash
python servo_receiver_udp.py --mode udp
```

**On Your Workstation:**
```bash
# Set the ip address for pi, move blue servo by +5 degrees
python3 send_servo_udp.py --ip 192.168.2.189 step --blue 5

# Check current servo status
python3 send_servo_udp.py --ip 192.168.2.189 status

# Move servos to home position
python3 send_servo_udp.py --ip 192.168.2.189 home
```

**Note:** Replace `192.168.2.189` with your Raspberry Pi's actual IP address.

---

## Method 3: Remote ROS Control

Control servos using ROS topics from your workstation.

**On Raspberry Pi (start receiver first):**
```bash
python servo_receiver_udp.py --mode udp
```

**On Your Workstation:**

1. **Start the ROS node** (Terminal 1):
```bash
python3 ros_send_servo.py
```

2. **Send commands via ROS topic** (Terminal 2):
```bash
# Set servo positions: [blue_angle, green_angle]
# Example: blue=40°, red=70°
rostopic pub /servo/set std_msgs/Float32MultiArray "data: [40, 70]" -1

# Check current status (status topic should always be published)
rostopic echo /servo/status
```

**ROS Topic Details:**
- **Topic name:** `/servo/set`
- **Message type:** `std_msgs/Float32MultiArray`
- **Data format:** `[blue_servo_angle, green_servo_angle]`
- **Angle range:** 0-180 degrees

---

## Quick Command Reference

| Mode | Raspberry Pi Command | Workstation Command |
|------|---------------------|---------------------|
| **Keyboard** | `python servo_receiver_udp.py --mode curses` | N/A |
| **UDP** | `python servo_receiver_udp.py --mode udp` | `python3 send_servo_udp.py --ip <IP> <cmd>` |
| **ROS** | `python servo_receiver_udp.py --mode udp` | `python3 ros_send_servo.py` + `rostopic pub` |

## Performance Optimization

- Use USB 3.0 connection for RealSense camera
- Ensure stable network connection
- Adjust bitrate based on network capacity
- Consider using wired Ethernet for better stability

## Security Notes

- UDP streaming is unencrypted
- Use on trusted networks only

# Other Sensors

## Assistive Button (Audio Input)

The assistive button is a physical button that connects via audio jack and is treated as an audio input device. It can be used as a soft e-stop or for other control purposes.

### Testing Button Detection

**On Raspberry Pi:**

To test whether button presses can be detected, run the test script with monitoring enabled:

**Parameters:**
- `--id <number>`: Audio input device index (required). Use without `--id` to list available input devices.
- `--monitor`: Enable continuous monitoring mode to print signal values every 0.5 seconds
- `--threshold <number>`: Detection threshold (default: 200). Lower values make detection more sensitive.
- `--debug`: Enable detailed debug output for troubleshooting

**Example Usage:**

```bash
# This would list available audio input devices
python3 test_button.py

# Test button with device ID 10, monitoring enabled, custom threshold
python3 test_button.py --id 10 --monitor --threshold 200
```

**Note:** The script will print "E-stop pressed!" when a button press is detected. Press Ctrl+C to stop monitoring.