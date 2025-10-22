#FaceScore Viewer GUI - Simple Version
#"รู้หน้า รู้คะแนน" 
"""
face_locations
face_encodings
compare_faces
load_image_file"""

import cv2
import face_recognition
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import threading

# กำหนดโฟลเดอร์ข้อมูล
DATASET_FOLDER = "D:/KMUTNB/Com_pro/Project_1/Make_Face_ME/dataset"

# ตัวแปรสำหรับข้อมูลใบหน้า
known_face_encodings = []
known_face_names = []
all_scores = {}

# ตัวแปรควบคุมกล้องและสถานะ
cap = None
is_running = False
current_frame = None

# ตัวแปรสำหรับ widget
root = None
start_button = None
status_label = None
video_label = None

def setup_gui():
    """สร้างหน้าต่างและ widget หลัก"""
    global root, start_button, status_label, video_label

    root.title("FaceScore Viewer")
    root.geometry("900x650")
    root.configure(bg='#f0f0f0')

    # หัวข้อ
    tk.Label(root, text="FaceScore Viewer",font=('Arial', 16, 'bold'),bg='#f0f0f0',pady=10).pack()

    main_frame = tk.Frame(root, bg='#f0f0f0')
    main_frame.pack(fill='both', expand=True, padx=20, pady=10)

    # แถบควบคุม
    control_frame = tk.Frame(main_frame, bg='#f0f0f0')
    control_frame.pack(fill='x', pady=(0, 10))

    start_button = tk.Button(control_frame,text="เริ่มกล้อง",font=('Arial', 10, 'bold'),bg='#4CAF50',fg='white',command=run_camera,padx=20)
    start_button.pack(side='left', padx=(0, 10))

    status_label = tk.Label(control_frame,text="สถานะ: พร้อมใช้งาน",font=('Arial', 10),fg='green',bg='#f0f0f0')
    status_label.pack(side='right')

    # พื้นที่แสดงวิดีโอ
    content_frame = tk.Frame(main_frame, bg='#f0f0f0')
    content_frame.pack(fill='both', expand=True)

    video_frame = tk.Frame(content_frame, bg='white', relief='sunken', bd=2)
    video_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))

    video_label = tk.Label(video_frame,text="กดปุ่ม 'เริ่มกล้อง' เพื่อเริ่มใช้งาน",font=('Arial', 12),bg='white',fg='gray')
    video_label.pack(expand=True)

def load_data():
    """โหลดข้อมูลใบหน้าและคะแนนจากโฟลเดอร์"""
    global known_face_encodings, known_face_names, all_scores
    update_status("กำลังโหลดข้อมูล...", "blue")

    known_face_encodings.clear()
    known_face_names.clear()
    all_scores.clear()

    if not os.path.isdir(DATASET_FOLDER):
        update_status("ไม่พบโฟลเดอร์ Dataset", "red")
        return

    loaded_count = 0

    for person_name in os.listdir(DATASET_FOLDER):
        person_folder = os.path.join(DATASET_FOLDER, person_name)
        if not os.path.isdir(person_folder):
            continue

        image_file = None
        score_file = None

        for f in os.listdir(person_folder):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_file = os.path.join(person_folder, f)
            elif f.lower().endswith('.txt'):
                score_file = os.path.join(person_folder, f)

        if image_file and score_file:
            try:
                image = face_recognition.load_image_file(image_file)
                face_encodings_list = face_recognition.face_encodings(image)

                if not face_encodings_list:
                    continue

                face_encoding = face_encodings_list[0]

                with open(score_file, "r", encoding='utf-8') as f:
                    scores = dict(line.strip().split('=') for line in f if '=' in line)
                    scores = {k.strip(): float(v.strip()) for k, v in scores.items()}

                known_face_encodings.append(face_encoding)
                known_face_names.append(person_name)
                all_scores[person_name] = scores
                loaded_count += 1

            except Exception as e:
                print(f"Error loading {person_name}: {e}")

    update_status(f"โหลดข้อมูลสำเร็จ - พบ {loaded_count} คน", "green")

def run_camera():
    """สลับสถานะกล้อง"""
    global is_running
    if not is_running:
        start_camera()
    else:
        stop_camera()

def start_camera():
    """เริ่มต้นกล้อง"""
    global cap, is_running
    if not known_face_encodings:
        messagebox.showwarning("คำเตือน", "กรุณาโหลดข้อมูลใบหน้าก่อน")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("ข้อผิดพลาด", "ไม่สามารถเปิดกล้องได้")
        return

    is_running = True
    start_button.config(text="หยุดกล้อง", bg='#f44336')
    update_status("กล้องทำงาน", "green")

    video_thread = threading.Thread(target=video_loop)
    video_thread.daemon = True
    video_thread.start()

def stop_camera():
    """หยุดกล้อง"""
    global is_running, cap
    is_running = False
    if cap:
        cap.release()

    start_button.config(text="เริ่มกล้อง", bg='#4CAF50')
    update_status("หยุดกล้อง", "blue")
    video_label.config(
        image='',
        text="กดปุ่ม 'เริ่มกล้อง' เพื่อเริ่มใช้งาน"
    )

def video_loop():
    """วนลูปอ่านภาพจากกล้องและแสดงผล"""
    global current_frame
    while is_running:
        ret, frame = cap.read()
        if not ret:
            break

        current_frame = frame.copy()

        # ย่อขนาดภาพเพื่อประมวลผลเร็วขึ้น
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)

        face_locations = face_recognition.face_locations(small_frame)
        if face_locations:
            face_encodings = face_recognition.face_encodings(small_frame, face_locations)
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                name = "Unknown"

                if True in matches:
                    first_match_index = matches.index(True)
                    name = known_face_names[first_match_index]

                # ขยายตำแหน่งใบหน้ากลับเป็นขนาดจริง
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                # วาดกรอบและชื่อ
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # แสดงคะแนนต่ำสุด/สูงสุด
                if name in all_scores:
                    scores = all_scores[name]
                    min_subj = min(scores, key=scores.get)
                    max_subj = max(scores, key=scores.get)
                    min_score = scores[min_subj]
                    max_score = scores[max_subj]

                    score_text = f"L: {min_subj}={min_score} H: {max_subj}={max_score}"
                    cv2.putText(frame, score_text, (left, bottom + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # แปลงภาพเป็นรูปแบบที่ tkinter แสดงผลได้
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image = image.resize((550, 400), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)

        root.after(0, update_video_display, photo)

def update_video_display(photo):
    """อัปเดตภาพบนหน้าต่าง"""
    if is_running:
        video_label.config(image=photo, text="")
        video_label.image = photo

def update_status(message, color="black"):
    """อัปเดตข้อความสถานะ"""
    status_label.config(text=f"สถานะ: {message}", fg=color)

def on_closing():
    """ปิดโปรแกรม"""
    global is_running
    if is_running:
        stop_camera()
    root.destroy()

def main():
    global root
    root = tk.Tk()
    setup_gui()
    load_data()
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
