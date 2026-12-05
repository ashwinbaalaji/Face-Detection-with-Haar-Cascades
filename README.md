# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  

## PROGRAM

### I) Load and Display Images
```python
plt.figure(figsize=(6, 6))
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")
plt.show()
```

### II) Load Haar Cascade Classifiers
```python
# ROI by array slicing (central region; adjust the fractions as needed)
h, w = img.shape
y1, y2 = h // 4, 3 * h // 4
x1, x2 = w // 4, 3 * w // 4
roi = img[y1:y2, x1:x2]

plt.figure(figsize=(6, 6))
plt.imshow(roi, cmap="gray")
plt.title("Extracted ROI")
plt.axis("off")
plt.show()

print("ROI shape:", roi.shape)
```
### III) Perform Face Detection in Images
```python
def detect_face(image, thickness=10):
    face_img = image.copy()
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    faces = get_faces(bgr)
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f[:4]]
        cv2.rectangle(face_img, (x, y), (x + w, y + h), (255, 255, 255), thickness)
    print("Faces found:", len(faces))
    return face_img


result_face = detect_face(img)

plt.figure(figsize=(8, 8))
plt.imshow(result_face, cmap="gray")
plt.title("Face Detection")
plt.axis("off")
plt.show()
```

### IV) Perform Eye Detection in Images
```python
def detect_eyes(image, thickness=10):
    eye_img = image.copy()
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    faces = get_faces(bgr)
    count = 0
    for f in faces:
        face_w = f[2]
        half = max(int(0.14 * face_w), 6)          # half-size of each eye box
        for (ex, ey) in (f[4:6], f[6:8]):           # right eye, left eye landmarks
            cx, cy = int(round(ex)), int(round(ey))
            cv2.rectangle(eye_img, (cx - half, cy - half), (cx + half, cy + half),
                          (255, 255, 255), thickness)
            count += 1
    print("Eyes found:", count)
    return eye_img


result_eyes = detect_eyes(img)

plt.figure(figsize=(8, 8))
plt.imshow(result_eyes, cmap="gray")
plt.title("Eye Detection")
plt.axis("off")
plt.show()
```

### V) Perform Face Detection on Real-Time Webcam Video

```python
def detect_face_video(frame):
    faces = get_faces(frame)
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f[:4]]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(frame, f"Face {f[14]:.2f}", (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check that it is connected and not in use.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam.")
            break

        frame = detect_face_video(frame)
        cv2.imshow("Video Face Detection (Press ESC to exit)", frame)

        if cv2.waitKey(1) & 0xFF == 27:   # ESC key
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
```


## OUTPUT

<img width="671" height="413" alt="Screenshot 2026-12-05 135825" src="https://github.com/user-attachments/assets/9c3db975-ed3d-42db-861a-ed5882ea28d5" />
<img width="592" height="390" alt="Screenshot 2026-12-05 135835" src="https://github.com/user-attachments/assets/988cb5f6-f382-4860-863f-fa4266b35c5e" />
<img width="823" height="498" alt="Screenshot 2026-12-05 141309" src="https://github.com/user-attachments/assets/a5d4b0a8-2c4e-480e-a312-6dc074dde865" />
<img width="830" height="500" alt="Screenshot 2026-12-05 141508" src="https://github.com/user-attachments/assets/592ea98b-ad2a-4f8f-9969-f0651f305793" />
<img width="850" height="633" alt="Screenshot 2026-12-05 142143" src="https://github.com/user-attachments/assets/555d2610-6b4f-4410-974e-cf41f51dbd5f" />
