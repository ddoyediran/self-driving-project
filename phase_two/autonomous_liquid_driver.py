import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

import cv2
import numpy as np
import threading
import time
import onnxruntime as ort


class AutonomousLiquidDriver(Node):
    def __init__(self):
        super().__init__('autonomous_liquid_driver')
        
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_image = None
        self.is_driving = True
        
        # Safety multiplier for first test run (0.7 = 70% of your recorded speed)
        # Increase to 1.0 once you see it handles turns cleanly!
        self.THROTTLE_SCALE = 0.80 # 0.70
        self.STEERING_SCALE = 0.80 # 1.00
        self.TARGET_HZ = 15.0
        self.TIME_STEP = 1.0 / self.TARGET_HZ
        
        # Persistent Liquid Neural Network hidden state (32 neurons)
        self.h_state = np.zeros((1, 32), dtype=np.float32)
        
        print("[AI] Loading Stateful Liquid Neural Network (ONNX)...")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        self.session = ort.InferenceSession(
            'liquid_driver.onnx',
            sess_options=opts,
            providers=['CPUExecutionProvider']
        )
        print("[AI] Liquid Driver loaded successfully!")
        
        # Publish directly to /controller/cmd_vel
        self.cmd_pub = self.create_publisher(Twist, '/controller/cmd_vel', 10)
        self.create_subscription(Image, '/ascamera/camera_publisher/rgb0/image', self.img_callback, 10)
        
        self.ai_thread = threading.Thread(target=self.drive_loop)
        self.ai_thread.start()

    def img_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            frame = cv2.resize(frame, (640, 480))
            with self.lock:
                self.latest_image = frame
        except Exception:
            pass

    def preprocess_image(self, frame):
        # Must match prepare_liquid_data.py & train_liquid.py 100%!
        resized = cv2.resize(frame, (200, 66))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        img_float = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (img_float - mean) / std
        
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw, axis=0)  # (1, 3, 66, 200)

    def safe_publish(self, twist):
        if rclpy.ok():
            try:
                self.cmd_pub.publish(twist)
            except Exception:
                pass

    def drive_loop(self):
        print("\n[SYSTEM] Waiting for camera feed...")
        while self.latest_image is None and self.is_driving:
            time.sleep(0.05)
            
        print("[SYSTEM] Camera detected! Starting 15 Hz Liquid AI Loop...")
        next_loop_time = time.monotonic()
        
        while self.is_driving:
            infer_start = time.monotonic()
            
            with self.lock:
                img_copy = self.latest_image.copy()
                
            tensor_img = self.preprocess_image(img_copy)
            
            # Run MobileNetV3 + Liquid CfC step, updating hidden state!
            action, self.h_state = self.session.run(
                None,
                {'img_frame': tensor_img, 'h_in': self.h_state}
            )
            
            raw_steer = float(action[0][0])
            raw_throt = float(action[0][1])
            
            # Scale & Clamp to safe physical limits
            steering = max(min(raw_steer * self.STEERING_SCALE, 2.5), -2.5)
            throttle = max(min(raw_throt * self.THROTTLE_SCALE, 0.35), 0.0)
            
            twist = Twist()
            twist.angular.z = steering
            twist.linear.x = throttle
            
            if self.is_driving:
                self.safe_publish(twist)
                
            infer_time = time.monotonic() - infer_start
            max_fps = 1.0 / infer_time if infer_time > 0 else 0.0
            
            # Pace to 15.0 Hz to match training dynamics
            next_loop_time += self.TIME_STEP
            sleep_dur = next_loop_time - time.monotonic()
            if sleep_dur > 0:
                time.sleep(sleep_dur)
            else:
                next_loop_time = time.monotonic()
                
            print(f"Steer: {steering:+.3f} | Throt: {throttle:+.3f} | AI Speed: {max_fps:5.1f} FPS")

    def emergency_stop(self):
        print("\n[SYSTEM] EMERGENCY STOP. Halting AI thread...")
        self.is_driving = False
        if self.ai_thread.is_alive():
            self.ai_thread.join()
            
        twist = Twist()
        twist.angular.z = 0.0
        twist.linear.x = 0.0
        if rclpy.ok():
            try:
                self.cmd_pub.publish(twist)
                time.sleep(0.5)
                self.cmd_pub.publish(twist)
                time.sleep(0.2)
                print("[SYSTEM] Motors halted cleanly.")
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = AutonomousLiquidDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.emergency_stop()
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()