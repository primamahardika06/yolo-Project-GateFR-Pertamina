import cv2
from ultralytics import YOLO

SUMBER = "video_test.mp4"      # ganti 0 untuk kamera, atau nama file video
SIMPAN = True                  # True = simpan hasil ke hasil_deteksi.mp4

model = YOLO("best.pt")
cap = cv2.VideoCapture(SUMBER)

if not cap.isOpened():
    raise RuntimeError(f"Tidak bisa membuka: {SUMBER}. Cek nama file dan lokasinya.")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = None
if SIMPAN:
    writer = cv2.VideoWriter("hasil_deteksi.mp4",
                             cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))

while True:
    ok, frame = cap.read()
    if not ok:
        break    # video selesai

    results = model(frame, conf=0.4, imgsz=640, verbose=False)
    annotated = results[0].plot()

    if writer:
        writer.write(annotated)
    cv2.imshow("Deteksi APD (tekan q untuk keluar)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()