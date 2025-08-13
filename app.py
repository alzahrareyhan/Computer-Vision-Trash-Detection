from flask import Flask, render_template, Response, url_for
from ultralytics import YOLO
from playsound import playsound
import cv2
import cvzone
import math
import threading
import time

app = Flask(__name__)
total_detected_trash = 0
detections_per_second = 0
start_time = time.time()
sound_played = False  # Menandakan apakah suara sudah dimainkan

#cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture("de2fab42.mp4")  # for video
model = YOLO("deteksiobjek12train.pt")

# Fungsi untuk pemutaran suara
def play_sound():
    global sound_played
    playsound("sound.mp3")
    sound_played = False  # Setelah pemutaran suara selesai, reset boolean

def generate_frames():
    global total_detected_trash
    global detections_per_second
    global start_time
    global sound_played

    detected_trash = False  # Menandakan apakah sampah terdeteksi atau tidak

    while True:
        success, img = cap.read()
        results = model(img, stream=True)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                conf = box.conf[0]
                if conf > 0.6:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    cvzone.cornerRect(img, (x1, y1, w, h))
                    cls = int(box.cls[0])

                    # Tambahkan tulisan "Terdeteksi"
                    cvzone.putTextRect(img, f'Sampah terdeteksi',(max(0, x1), max(35, y1)), scale=1, thickness=1)

                    detected_trash = True
        # Tambahkan tulisan "Deteksi per detik" di pojok kanan atas
        #detections_text = f'Deteksi: {detections_per_second}'
        #cv2.putText(img, detections_text, (20, 35),cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, (0, 0, 255), 2, cv2.LINE_AA)


        if detected_trash and not sound_played:
            # Lakukan sesuatu, misalnya tambahkan nilai
            total_detected_trash += 1

            # Hitung jumlah deteksi per detik
            elapsed_time = time.time() - start_time
            if elapsed_time >= 0.25:
                detections_per_second = total_detected_trash
                total_detected_trash = 0
                start_time = time.time()

                # Jalankan pemutaran suara dalam thread terpisah
                sound_thread = threading.Thread(target=play_sound)
                sound_thread.start()
                sound_played = True  # Set boolean agar suara tidak diputar ganda

            print(f"Total sampah terdeteksi: {total_detected_trash}, Deteksi per detik: {detections_per_second}")

            detected_trash = False

        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html', video_feed=url_for('video_feed'))


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=True)
