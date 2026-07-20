import sqlite3
import os
import database
from flask import Flask, render_template, send_file
from datetime import datetime

app = Flask(__name__)
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.db")
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.csv")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def index():
    # Make sure DB and tables exist
    database.init_db()
    
    conn = get_db_connection()
    
    # 1. Total registered students count
    total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    
    # 2. Total attendance logs marked today
    today_date = datetime.now().strftime("%Y-%m-%d")
    today_attendance = conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today_date,)).fetchone()[0]
    
    # 3. All attendance logs
    records = conn.execute("SELECT student_id, name, date, time FROM attendance ORDER BY date DESC, time DESC").fetchall()
    
    conn.close()
    
    return render_template(
        'index.html',
        total_students=total_students,
        today_attendance=today_attendance,
        records=records,
        today_date=today_date
    )

@app.route('/download')
def download_csv():
    # Regenerate CSV to make sure it is up-to-date
    database.export_attendance_to_csv()
    
    if os.path.exists(CSV_PATH):
        return send_file(
            CSV_PATH, 
            as_attachment=True, 
            download_name=f"Attendance_Report_{datetime.now().strftime('%Y-%m-%d')}.csv",
            mimetype="text/csv"
        )
    return "No attendance records available for download.", 404

if __name__ == '__main__':
    print("[INFO] Starting Attendance Web Dashboard on http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
