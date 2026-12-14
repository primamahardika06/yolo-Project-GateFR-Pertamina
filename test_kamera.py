import cv2
from ultralytics import YOLO

model = YOLO("best.pt")
cap = cv2.VideoCapture(0)   # 0 = kamera utama, coba 1 jika tidak muncul

if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka. Coba ganti angka 0 menjadi 1.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, conf=0.4, imgsz=640, verbose=False)
    annotated = results[0].plot()   # gambar dengan kotak dan label

    cv2.imshow("Deteksi APD (tekan q untuk keluar)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()