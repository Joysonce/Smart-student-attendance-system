import sqlite3
import os
import pandas as pd
from datetime import datetime

# Define path to the SQLite database
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.db")
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.csv")
DATABASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database")

def init_db():
    """Initializes the database, creates tables, and ensures required directories exist."""
    # Ensure database/ folder exists as per folder structure requirements
    if not os.path.exists(DATABASE_DIR):
        os.makedirs(DATABASE_DIR)
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create students table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL
        )
    """)
    
    # Create attendance table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE(student_id, date)
        )
    """)
    
    conn.commit()
    conn.close()

def add_student(student_id, name):
    """Registers a new student in the database. Returns True if successful, False if student_id exists."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO students (student_id, name) VALUES (?, ?)", 
            (student_id.strip(), name.strip())
        )
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        # Student ID already exists
        success = False
    finally:
        conn.close()
    return success

def get_student_by_id(student_id):
    """Retrieves student details by their student_id string."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, student_id, name FROM students WHERE student_id = ?", (student_id.strip(),))
    student = cursor.fetchone()
    conn.close()
    return student

def get_student_by_int_id(int_id):
    """Retrieves student details by their auto-incremented integer database ID (used by LBPH)."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, student_id, name FROM students WHERE id = ?", (int_id,))
    student = cursor.fetchone()
    conn.close()
    return student

def mark_attendance(student_id, name):
    """
    Marks attendance for a student. Prevents duplicates on the same date.
    Automatically updates the CSV export file.
    Returns:
        tuple: (success_boolean, status_message)
    """
    init_db()
    now = datetime.now()
    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Check if attendance is already marked for this student today
    cursor.execute(
        "SELECT * FROM attendance WHERE student_id = ? AND date = ?", 
        (student_id, current_date)
    )
    if cursor.fetchone() is not None:
        conn.close()
        return False, "Duplicate Attendance"
        
    try:
        cursor.execute(
            "INSERT INTO attendance (student_id, name, date, time) VALUES (?, ?, ?, ?)",
            (student_id, name, current_date, current_time)
        )
        conn.commit()
        conn.close()
        
        # Export to CSV automatically
        export_attendance_to_csv()
        return True, "Attendance Marked Successfully"
    except Exception as e:
        conn.close()
        return False, f"Database Error: {str(e)}"

def export_attendance_to_csv():
    """Queries all attendance records and exports them to attendance.csv using Pandas."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT student_id AS 'Student ID', name AS 'Name', date AS 'Date', time AS 'Time' FROM attendance"
    try:
        df = pd.read_sql_query(query, conn)
        df.to_csv(CSV_PATH, index=False)
    except Exception as e:
        print(f"Error exporting to CSV: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    init_db()
    print("Database and tables initialized successfully.")
