import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

try:
    from ros_robot_controller_msgs.msg import SetPWMServoState
    HAS_SERVO_MSG = True
except ImportError:
    HAS_SERVO_MSG = False

import cv2
import numpy as np
import time
import threading
import queue
import csv
from datetime import datetime


class SynchronizedDataCollector(Node):
    def __init__(self):
        super().__init__('sync_data_collector')
        
        self.frequency = 15.0
        self.time_step = 1.0 / self.frequency
        self.max_steps = 10000 
        self.is_recording = True
        self.has_camera_frame = False
        
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        
        # Shared Memory Variables
        self.latest_image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.latest_imu = np.zeros(6, dtype=np.float32)
        self.latest_action = np.zeros(2, dtype=np.float32)  # [angular.z, linear.x]
        self.latest_servo3 = 1500
        
        self.data_queue = queue.Queue()
        
        # ROS 2 Subscribers (Using /controller/cmd_vel!)
        self.create_subscription(Image, '/ascamera/camera_publisher/rgb0/image', self.img_callback, 10)
        self.create_subscription(Imu, '/imu', self.imu_callback, 10)
        self.create_subscription(Twist, '/controller/cmd_vel', self.cmd_callback, 10)
        
        if HAS_SERVO_MSG:
            self.create_subscription(
                SetPWMServoState,
                '/ros_robot_controller/pwm_servo/set_state',
                self.servo_callback,
                10
            )
        
        # Start Threads
        self.writer_thread = threading.Thread(target=self.disk_writer_loop)
        self.writer_thread.start()
        
        self.record_thread = threading.Thread(target=self.strict_record_loop)
        self.record_thread.start()
        
        self.get_logger().info("ROS 2 Node Started. Waiting for first camera frame...")

    def img_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            frame = cv2.resize(frame, (640, 480))
            with self.lock:
                self.latest_image = frame
                self.has_camera_frame = True
        except Exception:
            pass

    def imu_callback(self, msg):
        with self.lock:
            self.latest_imu = np.array([
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z,
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z
            ], dtype=np.float32)

    def cmd_callback(self, msg):
        with self.lock:
            self.latest_action = np.array([msg.angular.z, msg.linear.x], dtype=np.float32)

    def servo_callback(self, msg):
        try:
            for s in msg.state:
                for sid, spos in zip(s.id, s.position):
                    if sid == 3:
                        with self.lock:
                            self.latest_servo3 = int(spos)
        except Exception:
            pass

    # --- THREAD 1: Strict 15 Hz Timer ---
    def strict_record_loop(self):
        # Wait until the camera has sent at least one real frame (no black frames!)
        while self.is_recording and not self.has_camera_frame:
            time.sleep(0.05)
            
        if not self.is_recording:
            return
            
        print("\n[TIMER] Camera active! Recording at 15.0 Hz. DRIVE! (Ctrl+C to stop)")
        
        step_count = 0
        next_loop_time = time.monotonic()
        
        while self.is_recording and step_count < self.max_steps:
            with self.lock:
                img_copy = self.latest_image.copy()
                imu_copy = self.latest_imu.copy()
                act_copy = self.latest_action.copy()
                servo_copy = self.latest_servo3
                
            self.data_queue.put((step_count, img_copy, imu_copy, act_copy, servo_copy))
            
            # Print live diagnostics once per second so you can verify non-zero values!
            if step_count % 15 == 0:
                print(
                    f"[REC {step_count/15:5.1f}s] "
                    f"Steer(ang.z): {act_copy[0]:+.3f} | "
                    f"Throt(lin.x): {act_copy[1]:+.3f} | "
                    f"Servo3: {servo_copy}"
                )
                
            step_count += 1
            
            next_loop_time += self.time_step
            sleep_duration = next_loop_time - time.monotonic()
            
            if sleep_duration > 0:
                time.sleep(sleep_duration)
            else:
                next_loop_time = time.monotonic()
                
        print(f"\n[TIMER] Finished timing {step_count} frames. Finishing disk write...")

    # --- THREAD 2: Disk Writer ---
    def disk_writer_loop(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = f"driving_{timestamp}.avi"
        csv_path = f"driving_{timestamp}.csv"
        
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        video_out = cv2.VideoWriter(video_path, fourcc, self.frequency, (640, 480))
        
        csv_file = open(csv_path, 'w', newline='')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            'frame_id', 'accel_x', 'accel_y', 'accel_z',
            'gyro_x', 'gyro_y', 'gyro_z', 'steering', 'throttle', 'servo3_pwm'
        ])
        
        last_step = 0
        while self.is_recording or not self.data_queue.empty():
            try:
                step, img, imu, act, servo3 = self.data_queue.get(timeout=0.1)
                video_out.write(img)
                csv_writer.writerow([
                    step,
                    imu[0], imu[1], imu[2],
                    imu[3], imu[4], imu[5],
                    act[0], act[1], servo3
                ])
                last_step = step + 1
            except queue.Empty:
                pass
                
        video_out.release()
        csv_file.close()
        print(f"[WRITER] Saved {last_step} frames to '{video_path}' and '{csv_path}'!")


def main(args=None):
    rclpy.init(args=args)
    node = SynchronizedDataCollector()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nCtrl+C detected! Shutting down cleanly...")
    finally:
        node.is_recording = False
        node.record_thread.join()
        node.writer_thread.join()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()