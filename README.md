# Smart Attendance System

A complete, beginner-friendly Face Recognition Attendance System built with Python, OpenCV, SQLite, and Pandas. It runs on Windows 11 using VS Code and a standard laptop webcam.

This system detects and recognizes faces using the **Haar Cascade classifier** for detection and the **LBPH (Local Binary Patterns Histograms) Face Recognizer** for recognition, eliminating the need for complex packages like `dlib` or machine learning frameworks like TensorFlow/PyTorch.

---

## Features

* **Face Capture & Dataset Creation**: Automatically captures and crops 50 high-quality grayscale face images per student.
* **LBPH Training**: Trains a robust local model using OpenCV Contrib recognizer.
* **Real-time Recognition**: Runs a live camera feed recognizing students dynamically.
* **Automatic SQLite Logging**: Logs attendance records directly into a database.
* **Duplicate Prevention**: Intelligently prevents logging duplicate attendance for the same student on the same calendar day.
* **CSV Export**: Automatically exports/updates `attendance.csv` when a new record is added.
* **Visual On-screen Banner**: Displays a premium on-screen status banner ("Attendance Marked Successfully") when a student is recognized.

---

## Technologies Used

* **Python 3.10+**
* **OpenCV (opencv-python)** – Image capturing, frame processing, and Haar Cascade face detection.
* **OpenCV Contrib (opencv-contrib-python)** – LBPH face recognition algorithm.
* **SQLite (sqlite3)** – Embedded lightweight SQL database for storage.
* **Pandas** – Data analysis and CSV generation.

---

## Folder Structure

```text
SmartAttendanceSystem/
│
├── dataset/                            # Holds directories of student face images
├── trainer/                            # Holds the trained model (trainer.yml)
├── database/                           # Extra database backups/config folder
│
├── face_capture.py                     # Captures faces & registers students
├── train_model.py                      # Trains the face recognizer
├── attendance.py                       # Runs real-time recognition & logging
├── database.py                         # Manages SQLite DB & CSV export
│
├── attendance.db                       # Generated SQLite database file
├── attendance.csv                      # Generated CSV report file
├── requirements.txt                    # Project package dependencies
├── README.md                           # Documentation
└── haarcascade_frontalface_default.xml # Face detection Haar Cascade XML
```

---

## Installation Steps

Follow these steps to set up and run the project in VS Code on Windows 11:

### 1. Create Project Folder & Open in VS Code
1. Create a new folder named `SmartAttendanceSystem` on your computer.
2. Open VS Code, select **File > Open Folder...**, and select the folder you created.

### 2. Create and Activate Virtual Environment
Open the VS Code Terminal (`Ctrl + ~`) and run:
```powershell
# Create virtual environment named 'venv'
python -m venv venv

# Activate virtual environment
venv\Scripts\Activate.ps1
```
*(If you see an execution policy error on PowerShell, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try activating again).*

### 3. Install Dependencies
Make sure your virtual environment is active, then run:
```bash
pip install -r requirements.txt
```
*(This installs `opencv-python`, `opencv-contrib-python`, and `pandas`).*

---

## How It Works (Step-by-Step Run Guide)

### Step 1: Register a Student (`face_capture.py`)
Run the face capture script to register a student and capture face images:
```bash
python face_capture.py
```
1. Enter the student's ID (e.g., `S101`) and Name (e.g., `John Doe`).
2. The webcam will open. Look straight at the camera.
3. The system will automatically detect your face, draw a rectangle, and save 50 crops into `dataset/S101_John_Doe/`.
4. The webcam window closes automatically when 50 images are captured.

### Step 2: Train the Model (`train_model.py`)
Train the face recognizer using the captured images:
```bash
python train_model.py
```
* This script reads the dataset folder, maps images to database IDs, trains the LBPH model, and saves the trained data as `trainer/trainer.yml`.
* It prints the number of students trained and total images processed.

### Step 3: Run the Attendance System (`attendance.py`)
Start real-time face recognition and attendance logging:
```bash
python attendance.py
```
* The webcam will open. 
* When a registered face is detected:
  - It draws a **green rectangle** showing the student's name and confidence percentage.
  - It automatically marks their attendance in `attendance.db` and exports it to `attendance.csv`.
  - It displays a **green banner** at the bottom of the feed saying "Attendance Marked Successfully" (only once per student, preventing duplicates).
* When an unregistered face is detected, it shows a **red rectangle** with the label **"Unknown"**.
* Press `q` while focused on the camera window to quit.

### Step 4: Run the Web Dashboard (`dashboard.py`)
Open a beautiful web-based interface for teachers/administrators to view check-in logs:
```bash
python dashboard.py
```
* Open your browser and go to `http://127.0.0.1:5000` to access the Admin Portal.
* View total registered students, today's check-ins, and a live-syncing logs table.
* Filter results instantly using the real-time search box (by Student ID, Name, or Date).
* Download the full, structured attendance report by clicking the **Download Excel/CSV** button.

---

## Screenshots Section
*(Add your own screenshots here after running the system)*
* **Face Capture Window**: Shows facial bounding box and frame count tracker.
* **Live Attendance Feed**: Green boxes for recognized students and bottom notification banner.
* **Web Dashboard**: Dark-mode dashboard showing metrics and logs table.
* **Excel/CSV Export**: Shows the generated `attendance.csv` file structure.

---

## Future Improvements

1. **Email Alerts**: Automatically email attendance sheets to teachers/parents at the end of the day.
2. **Active Liveness Detection**: Integrate simple blink detection to prevent recognition from photos.
3. **Multiple Cascades**: Use eye and smile cascades to ensure active face presence.

---

## Troubleshooting Guide

### 1. "Webcam not detected" or camera doesn't open
* Ensure no other application (like Zoom, Teams, or Windows Camera app) is using your webcam.
* If you have an external USB camera, change the index in `cv2.VideoCapture(0)` to `1` or `2` in `face_capture.py` and `attendance.py`.

### 2. `AttributeError: module 'cv2' has no attribute 'face'`
* This occurs when the base `opencv-python` package is installed instead of `opencv-contrib-python`, or if they conflict.
* Run the following commands to perform a clean install:
  ```bash
  pip uninstall opencv-python opencv-contrib-python -y
  pip install opencv-contrib-python
  ```

### 3. "Empty dataset" error when running `train_model.py`
* Ensure you ran `face_capture.py` first and successfully captured all 50 images.
* Verify that a folder named `dataset` was created and contains folders with `.jpg` images.

### 4. Database locks or SQLite errors
* If you open `attendance.db` in an external SQL editor, make sure you close the connection, or SQLite might block the scripts from writing.
