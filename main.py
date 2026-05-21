import sys
import subprocess
import os

# --- ส่วนตรวจสอบและติดตั้ง Library อัตโนมัติ ---
def install_dependencies():
    required_packages = {
        "cv2": "opencv-python",
        "numpy": "numpy",
        "ultralytics": "ultralytics",
        "lap": "lapx",
        "PyQt5": "PyQt5" # เพิ่ม PyQt5 ในรายการติดตั้ง
    }
    
    for module, package in required_packages.items():
        try:
            if module == "lap":
                try: import lap
                except ImportError: import lapx
            else:
                __import__(module)
        except ImportError:
            print(f"📦 ไม่พบ {package} กำลังติดตั้ง...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ ติดตั้ง {package} สำเร็จ!")
            except Exception as e:
                print(f"❌ ติดตั้ง {package} ไม่สำเร็จ: {e}")

install_dependencies()

# --- Import Libraries ---
import cv2
import numpy as np
from ultralytics import YOLO
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont

# --- ฟังก์ชันระบุชื่อสี (Logic เดิมที่ปรับปรุงแล้ว) ---
def get_color_name(hsv_color):
    h, s, v = hsv_color
    if v < 40: return "Black"
    if s < 40:
        if v > 200: return "White"
        if v > 50: return "Gray"
        return "Black"
    if (0 <= h <= 10) or (160 <= h <= 180): return "Red"
    if 11 <= h <= 25: return "Orange"
    if 26 <= h <= 35: return "Yellow"
    if 36 <= h <= 85: return "Green"
    if 86 <= h <= 135: return "Blue"
    if 136 <= h <= 155: return "Purple/Pink"
    return "Unknown"

# --- Thread ประมวลผลวิดีโอ (Worker Thread) ---
class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    update_stats_signal = pyqtSignal(dict)

    def __init__(self, video_path):
        super().__init__()
        self.video_path = video_path
        self._run_flag = True
        self.model = YOLO('yolov8n.pt')
        self.car_color_history = {}
        self.final_counted_ids = {}
        self.color_counts = {}

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        
        # --- สำหรับ Image Stabilization (แก้ปัญหากล้องสั่น) ---
        prev_gray = None
        accum_transform = np.eye(2, 3) # Matrix สำหรับเก็บการสั่นที่สะสม

        while self._run_flag:
            success, frame = cap.read()
            if not success:
                break

            # 1. --- Simple Digital Stabilization (ช่วยให้การ Tracking นิ่งขึ้น) ---
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                # หาการเคลื่อนที่ระหว่างเฟรม (Optical Flow)
                points_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.3, minDistance=7)
                if points_prev is not None:
                    points_curr, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, points_prev, None)
                    idx = np.where(status == 1)[0]
                    if len(idx) > 5:
                        # หาการขยับของกล้อง
                        matrix, _ = cv2.estimateAffinePartial2D(points_prev[idx], points_curr[idx])
                        if matrix is not None:
                            # ปรับจูนค่าเล็กน้อยเพื่อกันการสั่น (Smoothing)
                            frame = cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            prev_gray = curr_gray

            # 2. YOLO Tracking
            # ปรับ conf=0.35 เพื่อให้จับวัตถุไกลๆ ที่ภาพไม่ชัดได้ดีขึ้น
            results = self.model.track(frame, persist=True, classes=[2, 3, 5, 7], conf=0.35, verbose=False)

            if results and len(results[0].boxes) > 0 and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                ids = results[0].boxes.id.cpu().numpy().astype(int)

                for box, obj_id in zip(boxes, ids):
                    x1, y1, x2, y2 = box
                    w_box, h_box = x2 - x1, y2 - y1
                    
                    # 3. --- กรองป้ายน้ำเงินและฉากหลัง (Advanced Filters) ---
                    # 3.1 Ground Zone Filter: ขยายพื้นที่ขึ้นไปถึง 45% เพื่อให้เห็นไกลขึ้น
                    center_y = (y1 + y2) / 2
                    if center_y < (frame.shape[0] * 0.45) or center_y > (frame.shape[0] * 0.98):
                        continue

                    # 3.2 Size & Aspect Ratio Filter (ปรับขนาดขั้นต่ำเป็น 25x25 สำหรับรถไกลๆ)
                    if w_box > (frame.shape[1] * 0.75):
                        continue
                    
                    if w_box < 25 or h_box < 25: continue
                    if not (0.6 <= (w_box / h_box) <= 3.0):
                        continue

                    # Color Analysis...
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    car_crop = frame[y1:y2, x1:x2]
                    if car_crop.size == 0: continue

                    h_c, w_c, _ = car_crop.shape
                    # Adaptive ROI สำหรับรถไกลมาก (เล็กกว่า 40px) ให้ดูตรงกลางเป็นหลัก
                    if h_c < 40:
                        ry1, ry2 = int(h_c*0.3), int(h_c*0.8)
                        rx1, rx2 = int(w_c*0.2), int(w_c*0.8)
                    else:
                        ry1, ry2 = int(h_c*0.6), int(h_c*0.9)
                        rx1, rx2 = int(w_c*0.3), int(w_c*0.7)
                    
                    roi = car_crop[ry1:ry2, rx1:rx2]
                    if roi.size == 0: continue
                    
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    detected_color = get_color_name((np.median(hsv[:,:,0]), np.median(hsv[:,:,1]), np.median(hsv[:,:,2])))

                    # 4. --- ระบบ Voting ที่ยืดหยุ่นตามระยะ ---
                    if obj_id not in self.car_color_history: self.car_color_history[obj_id] = {}
                    self.car_color_history[obj_id][detected_color] = self.car_color_history[obj_id].get(detected_color, 0) + 1
                    best_color = max(self.car_color_history[obj_id], key=self.car_color_history[obj_id].get)
                    
                    if obj_id not in self.final_counted_ids:
                        # ถ้ารถอยู่ไกล (ขนาดเล็ก) ต้องใช้เฟรมยืนยันมากขึ้นเพื่อกัน Error จากป้าย
                        threshold = 20 if h_c < 40 else 12
                        if self.car_color_history[obj_id][best_color] > threshold:
                            self.final_counted_ids[obj_id] = best_color
                            self.color_counts[best_color] = self.color_counts.get(best_color, 0) + 1
                            self.update_stats_signal.emit(self.color_counts)

                    # Draw overlays
                    disp_color = self.final_counted_ids.get(obj_id, f"Analyzing... ({detected_color})")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(frame, f"ID: {obj_id} {disp_color}", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            self.change_pixmap_signal.emit(frame)
        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

# --- PyQt5 GUI Main Window ---
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Car Color Detection System - PyQt5")
        self.setMinimumSize(1200, 800)
        self.setStyleSheet("background-color: #1e1e1e; color: white;")

        # Layouts
        main_layout = QHBoxLayout()
        left_layout = QVBoxLayout()
        right_layout = QVBoxLayout()

        # Video Display
        self.video_label = QLabel("Loading Video...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("border: 2px solid #333; background-color: black;")
        left_layout.addWidget(self.video_label, 4)

        # Statistics Panel
        stats_label = QLabel("📊 Vehicle Statistics")
        stats_label.setFont(QFont('Arial', 18, QFont.Bold))
        stats_label.setStyleSheet("color: #00ffcc; margin-bottom: 10px;")
        right_layout.addWidget(stats_label)

        self.stats_display = QLabel("No data yet...")
        self.stats_display.setFont(QFont('Consolas', 14))
        self.stats_display.setAlignment(Qt.AlignTop)
        self.stats_display.setStyleSheet("background-color: #2d2d2d; padding: 15px; border-radius: 10px; border: 1px solid #444;")
        right_layout.addWidget(self.stats_display)
        right_layout.addStretch()

        # Combine
        main_layout.addLayout(left_layout, 7)
        main_layout.addLayout(right_layout, 3)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # Start Video Thread
        self.thread = VideoThread("car_video.mp4")
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.update_stats_signal.connect(self.update_stats)
        self.thread.start()

    def update_image(self, cv_img):
        qt_img = self.convert_cv_qt(cv_img)
        self.video_label.setPixmap(qt_img)

    def update_stats(self, counts):
        text = ""
        # เรียงตามจำนวนจากมากไปน้อย
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        for color, count in sorted_counts:
            text += f"● {color:<12} : {count:>3} cars\n"
        self.stats_display.setText(text)

    def convert_cv_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio)
        return QPixmap.fromImage(p)

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
