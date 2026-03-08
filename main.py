import cv2
import numpy as np
import time

# Initialize webcam
cap = cv2.VideoCapture(0)

# Give the camera a moment to adjust to lighting
time.sleep(3)

# 1. CAPTURE BACKGROUND
# We take an average of multiple frames to get a clean, noise-free background
print("Capturing background... Please move out of the frame.")
background = None
for i in range(60):
    ret, frame = cap.read()
    if not ret:
        continue
    frame = cv2.flip(frame, 1)
    background = frame

print("Background captured! You can enter the frame now.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 2. DUAL-RANGE RED DETECTION
    # Red exists at both ends of the HSV spectrum (0-10 and 170-180)
    # We lower the Saturation and Value minimums to catch shadows/wrinkles
    
    # Lower Red Range (0-10)
    lower_red1 = np.array([0, 100, 40])   # Lowered Value to 40 for shadows
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

    # Upper Red Range (170-180)
    lower_red2 = np.array([160, 100, 40]) # Lowered Saturation to 100 for highlights
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    # Combine both masks
    mask = mask1 + mask2

    # 3. REFINEMENT (The "Anti-Wrinkle" Logic)
    kernel = np.ones((5, 5), np.uint8)
    
    # Remove small noise/speckles from the background
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # FILL HOLES: This fills in the gaps caused by shadows in wrinkles
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # DILATE: Slightly expand the mask to ensure no red edges are left
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    # BLUR: Soften the edges of the mask so the transition isn't jagged
    mask = cv2.GaussianBlur(mask, (7, 7), 0)

    # 4. APPLYING THE EFFECT
    mask_inv = cv2.bitwise_not(mask)

    # Extract the background where the red object is
    res1 = cv2.bitwise_and(background, background, mask=mask)
    
    # Extract the rest of the live frame where there is NO red
    res2 = cv2.bitwise_and(frame, frame, mask=mask_inv)

    # Merge the two
    final_output = cv2.addWeighted(res1, 1, res2, 1, 0)

    cv2.imshow("Invisibility Cloak", final_output)

    # Press 'ESC' to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()