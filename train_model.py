import cv2
import os
import numpy as np
import sys
import database

def main():
    print("==================================================")
    print("            Smart Attendance - Model Training     ")
    print("==================================================")
    
    # Initialize the database
    database.init_db()

    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trainer")
    
    # Ensure trainer directory exists
    if not os.path.exists(trainer_dir):
        os.makedirs(trainer_dir)

    # 1. Error Handling: Check if dataset directory exists and is not empty
    if not os.path.exists(dataset_dir):
        print("[ERROR] Dataset folder does not exist. Please run 'face_capture.py' first.")
        sys.exit(1)
        
    folders = [f for f in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, f))]
    if not folders:
        print("[ERROR] Dataset folder is empty. Please run 'face_capture.py' first to capture face data.")
        sys.exit(1)

    faces = []
    labels = []
    registered_students = set()
    total_images = 0

    print("[INFO] Loading images from dataset. Please wait...")

    for folder in folders:
        folder_path = os.path.join(dataset_dir, folder)
        
        # Parse student ID from folder name (Format: StudentID_StudentName)
        # Handle cases where folder is named differently or has multiple underscores
        parts = folder.split('_', 1)
        if len(parts) < 1:
            print(f"[WARNING] Invalid folder name format '{folder}'. Expected 'StudentID_StudentName'. Skipping.")
            continue
            
        student_id = parts[0]
        
        # Look up integer label from database
        student = database.get_student_by_id(student_id)
        if not student:
            print(f"[WARNING] Student ID '{student_id}' (folder '{folder}') is not registered in the database. Skipping.")
            continue
            
        db_int_id = student[0] # The primary key INTEGER id
        student_name = student[2]
        
        # Read all images inside student's folder
        img_files = [img for img in os.listdir(folder_path) if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not img_files:
            print(f"[WARNING] No face images found in directory '{folder}'. Skipping.")
            continue
            
        print(f"[INFO] Loading {len(img_files)} images for student: {student_name} (ID: {student_id})")
        
        for img_name in img_files:
            img_path = os.path.join(folder_path, img_name)
            
            # Read image in grayscale
            gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray_img is None:
                print(f"[WARNING] Could not read image '{img_path}'. Skipping.")
                continue
                
            faces.append(gray_img)
            labels.append(db_int_id)
            total_images += 1
            
        registered_students.add(student_id)

    # 2. Error Handling: Check if we have valid images and labels to train
    if len(faces) == 0:
        print("[ERROR] Training failed. No valid grayscale images were found in the dataset.")
        sys.exit(1)

    # 3. Create and train the LBPH Face Recognizer
    print("[INFO] Initializing LBPH Face Recognizer...")
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        print("\n[ERROR] OpenCV Contrib module is missing or not installed properly.")
        print("LBPH face recognition requires the 'opencv-contrib-python' package.")
        print("Please resolve this by running: ")
        print("    pip uninstall opencv-python opencv-contrib-python")
        print("    pip install opencv-contrib-python")
        sys.exit(1)

    print("[INFO] Training the model. This might take a few seconds...")
    try:
        recognizer.train(faces, np.array(labels))
    except Exception as e:
        print(f"[ERROR] An error occurred during training: {e}")
        sys.exit(1)

    # 4. Save the trained model
    trainer_file_path = os.path.join(trainer_dir, "trainer.yml")
    try:
        recognizer.write(trainer_file_path)
    except Exception as e:
        print(f"[ERROR] Failed to save trainer file: {e}")
        sys.exit(1)

    print("==================================================")
    print("            TRAINING COMPLETED SUCCESSFULLY       ")
    print("==================================================")
    print(f" - Number of students trained: {len(registered_students)}")
    print(f" - Total face images trained:  {total_images}")
    print(f" - Model saved at:             {trainer_file_path}")
    print("==================================================")

if __name__ == "__main__":
    main()
