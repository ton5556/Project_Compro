#FaceScore Viewer
#"รู้หน้า รู้คะแนน"

import cv2                      # เพราะใชเพื่อตรวจจับและแสดงผลภาพ
import face_recognition         # เพราะใชเพื่อตรวจจับและจดจำใบหน้า
import os                       # เพราะใชเพื่อจัดการไฟล์และโฟลเดอร์

# โฟลเดอร์หลัก
dataset_folder = "D:/KMUTNB/Com_pro/Project_1/Make_Face_ME/dataset"        # โฟลเดอร์ dataset

known_face_encodings = []                                                  # เก็บการเข้ารหัสใบหน้าที่รู้จัก ในรูปเเบบของ List
known_face_names = []                                                      # เก็บชื่อของใบหน้าที่รู้จัก    
all_scores = {}                                                            # เก็บคะแนนทั้งหมด

print("Loading known faces and scores...")                                 # โหลดใบหน้าที่รู้จักและคะแนน

if not os.path.isdir(dataset_folder):                                      # ตรวจสอบว่าโฟลเดอร์ dataset มีอยู่หรือไม่
    print(f"Error: Dataset folder not found at {dataset_folder}")          # แสดงข้อความผิดพลาดถ้าไม่พบโฟลเดอร์

for person_name in os.listdir(dataset_folder):                             # วนลูปผ่านแต่ละโฟลเดอร์ย่อยใน dataset
    person_folder = os.path.join(dataset_folder, person_name)              # โฟลเดอร์ของแต่ละบุคคล
    if not os.path.isdir(person_folder):                                   # ถ้าไม่ใช่โฟลเดอร์ ใหข้ามไป
        continue                                                           # ข้ามไปยังบุคคลถัดไป

    # หาไฟล์ภาพและไฟล์คะแนน
    image_file = None                                                      # ไฟล์ภาพ
    score_file = None                                                      # ไฟล์คะแนน
    for f in os.listdir(person_folder):                                    # วนลูปผ่านไฟล์ในโฟลเดอร์ของบุคคล
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):                  # ถ้าไฟล์เป็นภาพ
            image_file = os.path.join(person_folder, f)                    # กำหนดไฟล์ภาพ
        elif f.lower().endswith('.txt'):                                   # ถ้าไฟล์เป็นคะแนน
            score_file = os.path.join(person_folder, f)                    # กำหนดไฟล์คะแนน

    if image_file and score_file:                                          # ถ้าทั้งไฟล์ภาพและไฟล์คะแนนมีอยู่
        try:                                                               # ลองประมวลผลไฟล์
            print(f"Processing {person_name}...")                          # แสดงข้อความกำลังประมวลผล
            image = face_recognition.load_image_file(image_file)           # โหลดไฟล์ภาพ
            face_encodings_list = face_recognition.face_encodings(image)   # หาใบหน้าในภาพ
            if not face_encodings_list:                                    # 
                print(f"Warning: No face found in {image_file}. Skipping.")# แจ้งเตือนถ้าไม่พบใบหน้า
                continue                                                   # ข้ามไปยังบุคคลถัดไป
            face_encoding = face_encodings_list[0]                         # ใช้ใบหน้าแรกที่พบ

            with open(score_file, "r") as f:                               # เปิดไฟล์คะแนน
                scores = dict(line.strip().split('=') for line in f if '=' in line)  # อ่านคะแนนจากไฟล์
                scores = {k.strip(): float(v.strip()) for k, v in scores.items()}    # แปลงคะแนนเป็น float
 
            known_face_encodings.append(face_encoding)                     # เพิ่มการเข้ารหัสใบหน้าไปยังรายการ
            known_face_names.append(person_name)                           # เพิ่มชื่อไปยังรายการ
            all_scores[person_name] = scores                               # เพิ่มคะแนนไปยังพจนานุกรม
            print(f"Successfully loaded data for {person_name}.")          # แสดงข้อความโหลดข้อมูลสำเร็จ
        except Exception as e:                                             # จับข้อผิดพลาดที่เกิดขึ้น
            print(f"Error processing data for {person_name}: {e}")         # แสดงข้อความผิดพลาด
    else:                                                                  # ถ้าไฟล์ภาพหรือไฟล์คะแนนหายไป
        print(f"Warning: Missing image or score file for {person_name}. Skipping.")# แจ้งเตือนและข้ามไปยังบุคคลถัดไป

cap = cv2.VideoCapture(0)                                                  # เปิดกล้องเว็บแคม
 
while True:                                                                # วนลูปเพื่ออ่านภาพจากกล้อง
    ret, frame = cap.read()                                                # อ่านภาพจากกล้อง
    if not ret:                                                            # 
        print("Camera error")                                              # แสดงข้อความผิดพลาดถ้ากล้องมีปัญหา
        break                                                              # ออกจากลูป

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)                     # แปลงภาพจาก BGR เป็น RGB โน็ตบุคของผมเซฟเป็นภาพ BGR
    small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)          # ย่อภาพให้เล็กลงเพื่อประมวลผลเร็วขึ้น

    face_locations = face_recognition.face_locations(small_frame)          # หาใบหน้าในภาพขนาดเล็ก
    if face_locations:                                                     # ถ้าพบใบหน้า
        face_encodings = face_recognition.face_encodings(small_frame, face_locations)          # หาใบหน้าที่เข้ารหัสในภาพขนาดเล็ก
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):  # วนลูปผ่านแต่ละใบหน้าและตำแหน่ง
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)      # เปรียบเทียบใบหน้าที่รู้จักกับใบหน้าที่ตรวจพบ
            name = "Unknown"                                               # ตั้งชื่อเริ่มต้นเป็น "ไม่รู้จัก"
            if True in matches:                                            # ถ้าพบการจับคู่
                first_match_index = matches.index(True)                    # หาอินเด็กซ์ของการจับคู่แรก
                name = known_face_names[first_match_index]                 # ใช้ชื่อนั้น
 
            top *= 4                                                       # ปรับขนาดตำแหน่งกลับไปยังขนาดเดิม
            right *= 4                                                    
            bottom *= 4                                                   
            left *= 4                                                      
 
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)                        # วาดสี่เหลี่ยมรอบใบหน้า
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2) # แสดงชื่อใต้สี่เหลี่ยม

            # แสดงคะแนนต่ำสุดและสูงสุด พร้อมชื่อวิชา
            if name in all_scores:                                         # ถ้าชื่ออยู่ในพจนานุกรมคะแนน
                scores = all_scores[name]                                  # ดึงคะแนนสำหรับชื่อ
                min_subj = min(scores, key=scores.get)                     # หาชื่อวิชาที่มีคะแนนต่ำสุด
                max_subj = max(scores, key=scores.get)                     # หาชื่อวิชาที่มีคะแนนสูงสุด
                min_score = scores[min_subj]                               # ดึงคะแนนต่ำสุด
                max_score = scores[max_subj]                               # ดึงคะแนนสูงสุด
                score_text = f"L: {min_subj}={min_score} H: {max_subj}={max_score}" # สร้างข้อความคะแนน
                cv2.putText(frame, score_text, (left, bottom + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2) # แสดงข้อความคะแนนใต้ชื่อ

    cv2.imshow("Real-Time Face Recognition", frame)                        # แสดงภาพผลลัพธ์

    if cv2.waitKey(1) & 0xFF == ord('q'):                                  # กด 'q' เพื่อออกจากลูป                          
        break                                                              # ออกจากลูป                                              

cap.release()                                                              # ปิดกล้อง
cv2.destroyAllWindows()                                                    # ปิดหน้าต่างทั้งหมดของ OpenCV                                                   