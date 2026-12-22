import cv2
import numpy as np
import glob
import os
import random

CHECKERBOARD = (9, 6)
subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
calibration_flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_FIX_SKEW

objp = np.zeros((1, CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[0,:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

objpoints = [] 
imgpoints = [] 

images = glob.glob('calibration_images/*.jpg')
if not images:
    print("Error: No images found!")
    exit()

print(f"Found {len(images)} images. Looking for corners...")
_img_shape = None

for fname in images:
    img = cv2.imread(fname)
    if _img_shape == None:
        _img_shape = img.shape[:2]
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, 
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
    
    if ret == True:
        corners2 = cv2.cornerSubPix(gray, corners, (3,3), (-1,-1), subpix_criteria)
        objpoints.append(objp)
        imgpoints.append(corners2)

N_OK = len(objpoints)
print(f"\nSuccessfully found corners in {N_OK} out of {len(images)} images.")

# --- THE ROBUST LOOP ---
# We only need ~20 images for a good calibration. 
# We will randomly try subsets of 20 images until we find a batch without a "poison" image.
sample_size = min(20, N_OK)
max_attempts = 50
success = False

print(f"\nStarting robust calibration (Testing random groups of {sample_size} images)...")

for attempt in range(1, max_attempts + 1):
    # Pick a random subset of images
    indices = random.sample(range(N_OK), sample_size)
    sub_objpoints = [objpoints[i] for i in indices]
    sub_imgpoints = [imgpoints[i] for i in indices]
    
    K = np.zeros((3, 3))
    D = np.zeros((4, 1))
    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(sample_size)]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(sample_size)]
    
    try:
        rms, _, _, _, _ = cv2.fisheye.calibrate(
            sub_objpoints, sub_imgpoints, gray.shape[::-1],
            K, D, rvecs, tvecs, calibration_flags, 
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        )
        print(f"\n=== Calibration Successful on Attempt {attempt}! ===")
        print(f"RMS Error: {rms:.4f} (Ideally < 1.0)")
        
        np.savez('fisheye_calib.npz', K=K, D=D, img_size=gray.shape[::-1])
        print("Saved camera mathematical model to 'fisheye_calib.npz'")
        success = True
        break # Exit the loop, we are done!
        
    except Exception as e:
        # Silently fail and try the next random batch
        pass

if not success:
    print("\nFailed! All attempts contained a bad image. You may need to retake the photos, ensuring the board is always slightly tilted.")