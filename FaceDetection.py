import cv2

# Load Haar Cascade files
print("Loading cascade classifiers...")
face_cascade = cv2.CascadeClassifier("Face Detection/haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("Face Detection/haarcascade_eye.xml")
smile_cascade = cv2.CascadeClassifier("Face Detection/haarcascade_smile.xml")

# Check if cascades loaded correctly
if face_cascade.empty() or eye_cascade.empty() or smile_cascade.empty():
    print("Error: Could not load cascade files. Check the file paths!")
    exit()

print("Cascades loaded successfully!")

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Camera started. Press 'q' to exit.")

# Keep track of previous detections (to avoid repeated prints)
prev_faces, prev_eyes, prev_smiles = 0, 0, 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Warning: Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        # Only print once when faces disappear
        if prev_faces > 0:
            print("\nNo face detected. Please look at the camera.")
            prev_faces, prev_eyes, prev_smiles = 0, 0, 0

    else:
        total_eyes = 0
        total_smiles = 0

        for (x, y, w, h) in faces:
            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)

            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]

            # Detect eyes
            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
            total_eyes += len(eyes)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            # Detect smiles
            smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 22)
            total_smiles += len(smiles)
            for (sx, sy, sw, sh) in smiles:
                cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (36, 255, 12), 2)

        # Print when detection changes
        if (len(faces) != prev_faces) or (total_eyes != prev_eyes) or (total_smiles != prev_smiles):
            print("\n==============================")
            print("Face detected!")
            print(f"Faces: {len(faces)}")
            print(f"Eyes: {total_eyes if total_eyes > 0 else 'Not detected'}")
            print(f"Smiles: {total_smiles if total_smiles > 0 else 'Not detected'}")
            print("==============================")

            prev_faces, prev_eyes, prev_smiles = len(faces), total_eyes, total_smiles

    # Show video
    cv2.imshow("Face Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\nExit key pressed. Closing program...")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Camera closed successfully. Goodbye!")
