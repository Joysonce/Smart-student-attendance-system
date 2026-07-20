import cv2
import os
import shutil
import time
import sys
import database

# Copy Haar cascade XML to root if it does not exist
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
if not os.path.exists(CASCADE_FILENAME):
    cv2_cascade_path = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
    if os.path.exists(cv2_cascade_path):
        try:
            shutil.copy(cv2_cascade_path, CASCADE_FILENAME)
            print(f"[INFO] Copied {CASCADE_FILENAME} to project root.")
        except Exception as e:
            print(f"[ERROR] Failed to copy cascade file: {e}")
    else:
        print(f"[ERROR] Could not locate {CASCADE_FILENAME} in OpenCV installation.")
        print("Please download it manually and place it in the project root folder.")

def main():
    # Initialize the database
    database.init_db()

    print("==================================================")
    print("        Smart Attendance - Face Registration      ")
    print("==================================================")
    
    # 1. Ask user for student information
    student_id = input("Enter Student ID: ").strip()
    if not student_id:
        print("[ERROR] Student ID cannot be empty.")
        sys.exit(1)
        
    student_name = input("Enter Student Name: ").strip()
    if not student_name:
        print("[ERROR] Student Name cannot be empty.")
        sys.exit(1)

    # Check if student ID already exists in DB
    existing_student = database.get_student_by_id(student_id)
    if existing_student:
        print(f"[WARNING] Student ID '{student_id}' is already registered as '{existing_student[2]}'.")
        choice = input("Do you want to re-capture faces for this student? (y/n): ").strip().lower()
        if choice != 'y':
            print("Registration cancelled.")
            sys.exit(0)
    else:
        # Register student in the database
        success = database.add_student(student_id, student_name)
        if not success:
            print("[ERROR] Failed to register student in database.")
            sys.exit(1)
        print(f"[INFO] Registered '{student_name}' with ID '{student_id}' in database.")

    # Create dataset folder if not exists
    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    # Create folder for this student
    # Use StudentID_StudentName format as required
    # Replace invalid folder characters just in case
    folder_name = f"{student_id}_{student_name}".replace(" ", "_")
    student_dataset_dir = os.path.join(dataset_dir, folder_name)
    if not os.path.exists(student_dataset_dir):
        os.makedirs(student_dataset_dir)

    # 2. Initialize Haar Cascade face detector
    if not os.path.exists(CASCADE_FILENAME):
        print(f"[ERROR] Haar Cascade file '{CASCADE_FILENAME}' is missing.")
        sys.exit(1)
        
    face_cascade = cv2.CascadeClassifier(CASCADE_FILENAME)
    if face_cascade.empty():
        print(f"[ERROR] Failed to load Haar Cascade from '{CASCADE_FILENAME}'.")
        sys.exit(1)

    # 3. Open webcam
    print("[INFO] Opening webcam... Please look directly at the camera.")
    cap = cv2.VideoCapture(0)
    
    # Error handling for webcam not detected
    if not cap.isOpened():
        print("[ERROR] Webcam not detected. Please ensure your camera is connected and not in use by another app.")
        sys.exit(1)

    count = 0
    time.sleep(1.5) # Give the camera a moment to warm up/adjust exposure
    
    print("[INFO] Starting face capture. Tilt and rotate your head slowly for better results.")
    
    last_capture_time = time.time()
    capture_interval = 0.1 # 100ms interval between captures for varying angles

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to grab frame from webcam.")
                break
                
            # Keep a clean copy of the frame to display, and convert to grayscale for cascade
            display_frame = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.2, 
                minNeighbors=5, 
                minSize=(100, 100)
            )
            
            # Draw instructions
            cv2.putText(display_frame, f"Capturing: {count}/50", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, "Press 'q' to quit early", (20, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

            # Process detected faces
            for (x, y, w, h) in faces:
                # Draw a bounding rectangle around the face
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                # Check interval to capture pictures (prevents getting identical frames in a split second)
                current_time = time.time()
                if count < 50 and (current_time - last_capture_time >= capture_interval):
                    count += 1
                    # Crop and resize the face for standardizing training
                    face_roi = gray[y:y+h, x:x+w]
                    face_roi_resized = cv2.resize(face_roi, (200, 200))
                    
                    # Save image inside dataset directory
                    img_name = f"{count}.jpg"
                    img_path = os.path.join(student_dataset_dir, img_name)
                    cv2.imwrite(img_path, face_roi_resized)
                    
                    last_capture_time = current_time
                    
                    # Highlight captured frame on screen
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 3)

            # Display frame
            cv2.imshow("Face Registration", display_frame)
            
            # Break loop when count reaches 50 or user presses 'q'
            if count >= 50:
                print(f"[SUCCESS] Successfully captured 50 images for {student_name}.")
                break
                
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[WARNING] Registration interrupted by user.")
                break
                
    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Webcam released and windows closed.")

if __name__ == "__main__":
    main()
