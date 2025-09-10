import cv2
import face_recognition
import os

# โฟลเดอร์รูปภาพและคะแนน
pictures_folder = "D:/Python/Make_Face_ME/dataset/pictures"
scores_folder = "D:/Python/Make_Face_ME/dataset/scores"

known_face_encodings = []
known_face_names = []
all_scores = {}

print("Loading known faces and scores...")

if not os.path.isdir(pictures_folder):
    print(f"Error: Pictures folder not found at {pictures_folder}")
if not os.path.isdir(scores_folder):
    print(f"Error: Scores folder not found at {scores_folder}")

for image_filename in os.listdir(pictures_folder):
    name, ext = os.path.splitext(image_filename)
    if ext.lower() not in ('.jpg', '.jpeg', '.png'):
        continue

    image_path = os.path.join(pictures_folder, image_filename)
    score_path = os.path.join(scores_folder, name + ".txt")

    if os.path.exists(image_path) and os.path.exists(score_path):
        try:
            print(f"Processing {name}...")
            image = face_recognition.load_image_file(image_path)
            face_encodings_list = face_recognition.face_encodings(image)
            if not face_encodings_list:
                print(f"Warning: No face found in {image_path}. Skipping.")
                continue
            face_encoding = face_encodings_list[0]

            with open(score_path, "r") as f:
                scores = dict(line.strip().split('=') for line in f if '=' in line)
                scores = {k.strip(): float(v.strip()) for k, v in scores.items()}

            known_face_encodings.append(face_encoding)
            known_face_names.append(name)
            all_scores[name] = scores
            print(f"Successfully loaded data for {name}.")
        except Exception as e:
            print(f"Error processing data for {name}: {e}")
    else:
        print(f"Warning: Missing image or score file for {name}. Skipping.")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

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

            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # แสดงคะแนนต่ำสุดและสูงสุด พร้อมชื่อวิชา
            if name in all_scores:
                scores = all_scores[name]
                min_subj = min(scores, key=scores.get)
                max_subj = max(scores, key=scores.get)
                min_score = scores[min_subj]
                max_score = scores[max_subj]
                score_text = f"L: {min_subj}={min_score} H: {max_subj}={max_score}"
                cv2.putText(frame, score_text, (left, bottom + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Real-Time Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()