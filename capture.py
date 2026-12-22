import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os

class CameraCalibrator(Node):
    def __init__(self):
        super().__init__('camera_calibrator')
        
        # Listening to the Hiwonder RGB camera topic
        self.subscription = self.create_subscription(
            Image,
            '/ascamera/camera_publisher/rgb0/image',
            self.image_callback,
            10)
            
        self.bridge = CvBridge()
        self.count = 0
        
        if not os.path.exists('calibration_images'):
            os.makedirs('calibration_images')
            
        print("Listening to ROS camera topic...")
        print("Press 'SPACE' to save a photo, 'q' to quit.")

    def image_callback(self, msg):
        # Convert the ROS Image message into a standard OpenCV image
        try:
            # "bgr8" is the standard OpenCV color format
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        cv2.imshow("ROS Camera Stream", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            img_name = f"calibration_images/calib_{self.count}.jpg"
            cv2.imwrite(img_name, frame)
            print(f"Saved {img_name}")
            self.count += 1
        elif key == ord('q'):
            print("Quitting...")
            rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = CameraCalibrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Clean up resources
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()