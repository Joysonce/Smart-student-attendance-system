import cv2
import os
import sys
import time
import database

# Threshold for LBPH recognizer (lower distance means better match)
# A distance of 0 is a perfect match. 
# Usually, distance below 75 is a good match for LBPH.
CONFIDENCE_THRESHOLD = 75.0

CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
TRAINER_FILENAME = os.path.join("trainer", "trainer.yml")

def main():
    print("==================================================")
    print("            Smart Attendance - System Run         ")
    print("==================================================")

    # Initialize database
    database.init_db()

    # 1. Error Handling: Check if Haar Cascade file exists
    if not os.path.exists(CASCADE_FILENAME):
        # Try to restore from cv2 data just in case
        cv2_cascade_path = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
        if os.path.exists(cv2_cascade_path):
            import shutil
            shutil.copy(cv2_cascade_path, CASCADE_FILENAME)
        else:
            print(f"[ERROR] Haar Cascade file '{CASCADE_FILENAME}' is missing.")
            sys.exit(1)

    # 2. Error Handling: Check if trainer file exists
    if not os.path.exists(TRAINER_FILENAME):
        print(f"[ERROR] Model trainer file '{TRAINER_FILENAME}' not found.")
        print("Please register faces first using 'face_capture.py', then train the model using 'train_model.py'.")
        sys.exit(1)

    # 3. Load Haar Cascade and trained LBPH Face Recognizer
    face_cascade = cv2.CascadeClassifier(CASCADE_FILENAME)
    if face_cascade.empty():
        print(f"[ERROR] Failed to load Haar Cascade from '{CASCADE_FILENAME}'.")
        sys.exit(1)

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        print("[ERROR] OpenCV Contrib module is missing or not installed properly.")
        print("Please install 'opencv-contrib-python' for LBPH face recognition.")
        sys.exit(1)

    try:
        recognizer.read(TRAINER_FILENAME)
    except Exception as e:
        print(f"[ERROR] Failed to read trainer file '{TRAINER_FILENAME}': {e}")
        sys.exit(1)

    # 4. Open webcam
    print("[INFO] Opening webcam... Press 'q' to exit.")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Webcam not detected. Please ensure your camera is connected and not in use.")
        sys.exit(1)

    # UI variables for lingering notification banner
    banner_message = ""
    banner_expiry = 0.0

    # Dictionary to keep track of UI status of recently recognized students in the current session
    # e.g., student_id -> "Marked Successfully" or "Already Marked"
    session_status = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to grab frame from webcam.")
                break

            # Convert to grayscale for detection and prediction
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(80, 80)
            )

            for (x, y, w, h) in faces:
                # Region of interest for face detection (grayscale)
                face_roi = gray[y:y+h, x:x+w]
                face_roi_resized = cv2.resize(face_roi, (200, 200))
                
                # Predict face identity
                db_int_id, distance = recognizer.predict(face_roi_resized)
                
                # Fetch student from DB using the integer ID
                student = database.get_student_by_int_id(db_int_id)
                
                # Default values for unrecognized faces
                name = "Unknown"
                student_id = None
                is_recognized = False
                color = (0, 0, 255) # Red for unknown
                
                # Calculate confidence percentage for display
                # distance of 0 -> 100% confidence. distance >= 100 -> 0% confidence.
                confidence_pct = max(0.0, 100.0 - distance)
                
                # Check if recognized within threshold
                if student and distance < CONFIDENCE_THRESHOLD:
                    is_recognized = True
                    db_id, student_id, name = student
                    color = (0, 255, 0) # Green for recognized
                    
                    # Mark attendance in database
                    success, status_msg = database.mark_attendance(student_id, name)
                    
                    if success:
                        print(f"[SUCCESS] {status_msg} for {name} (ID: {student_id})")
                        banner_message = "Attendance Marked Successfully"
                        banner_expiry = time.time() + 4.0 # Show banner for 4 seconds
                        session_status[student_id] = "Marked Successfully"
                    else:
                        if student_id not in session_status:
                            session_status[student_id] = status_msg  # e.g., "Duplicate Attendance"

                # Draw rectangle around face
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Draw text boxes for details
                if is_recognized:
                    status_text = session_status.get(student_id, "")
                    if status_text == "Duplicate Attendance":
                        status_text = "Already Marked"
                        
                    cv2.putText(frame, f"{name}", (x, y - 25), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                    cv2.putText(frame, f"Conf: {confidence_pct:.1f}% ({status_text})", (x, y - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
                else:
                    cv2.putText(frame, "Unknown", (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            # Draw lingering success banner if active
            if time.time() < banner_expiry:
                # Black background banner at bottom of the frame
                h_frame, w_frame, _ = frame.shape
                cv2.rectangle(frame, (0, h_frame - 45), (w_frame, h_frame), (0, 128, 0), cv2.FILLED)
                cv2.putText(frame, banner_message, (int(w_frame/2) - 150, h_frame - 15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Display active instructions on frame
            cv2.putText(frame, "Press 'q' to Quit", (15, 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            # Display the frame
            cv2.imshow("Smart Attendance System", frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Webcam released and windows closed.")

if __name__ == "__main__":
    main()
