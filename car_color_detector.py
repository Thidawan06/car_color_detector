import sys
import cv2
import numpy as np
import os
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QLabel, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from ultralytics import YOLO
class SimpleTracker:
    """A minimal IoU-based tracker to assign persistent IDs to detections.
    Keeps tracks for a number of frames and assigns a new ID when no
    matching track is found.
    """
    def __init__(self, max_lost=30, iou_threshold=0.3):
        self.next_id = 1
        self.tracks = {}  # id -> {'bbox':(x1,y1,x2,y2), 'lost':0, 'color':None}
        self.max_lost = max_lost
        self.iou_thr = iou_threshold

    @staticmethod
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        interArea = interW * interH
        if interArea == 0:
            return 0.0
        boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
        boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou

    def update(self, detections, colors):
        """Update tracker with list of detections and parallel list of color labels.
        detections: list of (x1,y1,x2,y2)
        colors: list of color strings parallel to detections
        Returns list of newly created (id, color) pairs.
        """
        new_created = []
        if len(self.tracks) == 0:
            for det, col in zip(detections, colors):
                tid = self.next_id
                self.next_id += 1
                # store color votes per track for robustness over time
                self.tracks[tid] = {
                    'bbox': det,
                    'lost': 0,
                    'color_votes': {col: 1},
                    'color': col,
                    'age': 1,
                    'counted': False,
                }
                new_created.append((tid, col))
            return new_created

        # Build IoU matrix
        track_ids = list(self.tracks.keys())
        iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=float)
        for i, tid in enumerate(track_ids):
            tb = self.tracks[tid]['bbox']
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self.iou(tb, det)

        matched_tracks = set()
        matched_dets = set()

        # Greedy matching: for each track, assign best det if above threshold
        for i in range(len(track_ids)):
            best_j = int(iou_matrix[i].argmax()) if detections else -1
            if best_j >= 0 and iou_matrix[i, best_j] >= self.iou_thr and best_j not in matched_dets:
                tid = track_ids[i]
                self.tracks[tid]['bbox'] = detections[best_j]
                self.tracks[tid]['lost'] = 0
                # update color votes for this track and age
                if 'color_votes' not in self.tracks[tid]:
                    self.tracks[tid]['color_votes'] = {}
                vote_dict = self.tracks[tid]['color_votes']
                vote_dict[colors[best_j]] = vote_dict.get(colors[best_j], 0) + 1
                # update the chosen color by majority vote
                self.tracks[tid]['color'] = max(vote_dict.items(), key=lambda x: x[1])[0]
                # increment age (seen frames)
                self.tracks[tid]['age'] = self.tracks[tid].get('age', 0) + 1
                matched_tracks.add(tid)
                matched_dets.add(best_j)

        # Create new tracks for unmatched detections
        for j, det in enumerate(detections):
            if j in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                'bbox': det,
                'lost': 0,
                'color_votes': {colors[j]: 1},
                'color': colors[j],
                'age': 1,
                'counted': False,
            }
            new_created.append((tid, colors[j]))

        # Increment lost counter for unmatched tracks
        for tid in list(track_ids):
            if tid not in matched_tracks:
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] > self.max_lost:
                    del self.tracks[tid]

        return new_created


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    error_signal = pyqtSignal(str)

    def __init__(self, video_source):
        super().__init__()
        self._run_flag = True
        self.video_source = video_source
        # โหลดโมเดลแบบมี try/except เพื่อแสดงข้อผิดพลาดชัดเจนเวลาล้มเหลว
        self.model = None
        self.init_error = None
        self.init_traceback = None
        # พารามิเตอร์ที่ปรับได้
        self.conf = 0.25
        self.iou = 0.3
        self.min_area = 200  # ปรับเป็นค่า best-metric
        self.vehicle_classes = [2, 3, 5, 7]  # coco: car, motorcycle, bus, truck

        try:
            print("Loading YOLO model 'yolov8n.pt'...")
            self.model = YOLO('yolov8n.pt')
            print("YOLO model loaded.")
        except Exception as e:
            import traceback
            self.init_error = f"ไม่สามารถโหลดโมเดล YOLO: {e}"
            self.init_traceback = traceback.format_exc()
            print(self.init_error)
            print(self.init_traceback)

        # Tracker สำหรับให้ ID คงที่และการนับแบบไม่ซ้ำข้ามเฟรม
        # ค่า iou_threshold ปรับตาม best-metric
        self.tracker = SimpleTracker(max_lost=30, iou_threshold=0.3)
        # นับจำนวนรถแบบไม่ซ้ำตามสี (global across runtime)
        self.global_color_counts = {}
        # Predefined color swatches (BGR) and prototypes in Lab space for robust matching
        self.color_swatches_bgr = {
            'Red': (0, 0, 255),
            'Blue': (255, 0, 0),
            'Green': (0, 255, 0),
            'Yellow': (0, 255, 255),
            'White': (255, 255, 255),
            'Black': (0, 0, 0),
            'Gray': (128, 128, 128),
            'Silver/Light Gray': (192, 192, 192),
            'Orange/Brown': (0, 165, 255),
            'Purple': (128, 0, 128)
        }
        self.color_prototypes_lab = {}
        for name, bgr in self.color_swatches_bgr.items():
            lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
            self.color_prototypes_lab[name] = lab

        # parameters for color classification
        self.kmeans_max_samples = 2000
        self.kmeans_clusters = 2
        # number of frames required to confirm a track before counting (best-metric)
        self.confirm_frames = 1

    def get_color_name(self, hsv_pixel):
        # legacy placeholder kept for backward compat; prefer classify_color_lab
        return "Unknown"

    def classify_color_lab(self, bgr_roi, mask=None):
        """Classify color using Lab-space clustering and prototype matching.
        bgr_roi: BGR image (numpy array)
        mask: optional boolean mask of same h,w indicating pixels to consider
        returns: color_name (str)
        """
        h, w = bgr_roi.shape[:2]
        if h == 0 or w == 0:
            return "Unknown"

        # preprocess to reduce fence/noise
        try:
            proc = cv2.medianBlur(bgr_roi, 5)
        except Exception:
            proc = bgr_roi

        lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)

        # apply CLAHE on L to reduce lighting variation
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = lab[:, :, 0]
            lab[:, :, 0] = clahe.apply(l)
        except Exception:
            pass

        if mask is None:
            s = hsv[:, :, 1]
            v = hsv[:, :, 2]
            mask = (s > 25) & (v > 30)

        if np.count_nonzero(mask) == 0:
            # fallback: use whole ROI
            mask = np.ones((h, w), dtype=bool)

        # remove specular highlights from mask (very bright)
        v_chan = hsv[:, :, 2]
        mask = mask & (v_chan < 245)

        lab_pixels = lab[mask]
        if lab_pixels.size == 0:
            return "Unknown"

        # downsample for kmeans speed
        if lab_pixels.shape[0] > self.kmeans_max_samples:
            idx = np.random.choice(lab_pixels.shape[0], self.kmeans_max_samples, replace=False)
            lab_sample = lab_pixels[idx].astype(np.float32)
        else:
            lab_sample = lab_pixels.astype(np.float32)

        # choose number of clusters
        k = 1 if lab_sample.shape[0] < 50 else min(self.kmeans_clusters, max(1, lab_sample.shape[0] // 100))

        if k <= 1:
            center = np.mean(lab_sample, axis=0)
        else:
            try:
                lab_sample32 = lab_sample.reshape(-1, 3)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
                flags = cv2.KMEANS_PP_CENTERS
                _, labels, centers = cv2.kmeans(lab_sample32, k, None, criteria, 3, flags)
                labels = labels.reshape(-1)
                # pick largest cluster
                counts = np.bincount(labels)
                best = int(np.argmax(counts))
                center = centers[best]
            except Exception:
                center = np.mean(lab_sample, axis=0)

        # center is in Lab (OpenCV L in [0,255], a,b offset around 128)
        # quick chroma check to decide white/black/gray
        L, a, b = float(center[0]), float(center[1]), float(center[2])
        chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
        if chroma < 12.0:
            if L > 200:
                return 'White'
            if L < 40:
                return 'Black'
            # mid luminance low chroma -> gray/silver
            if L > 150:
                return 'Silver/Light Gray'
            return 'Gray'

        # otherwise match against prototypes
        best_name = 'Unknown'
        best_dist = float('inf')
        for name, proto in self.color_prototypes_lab.items():
            d = np.linalg.norm(center - proto)
            if d < best_dist:
                best_dist = d
                best_name = name

        return best_name

    def analyze_car_crop(self, car_crop):
        """วิเคราะห์สีหลักและประมาณว่ารถหันหน้า (Front) หรือหันหลัง (Rear).
        คืนค่า: (color_name, orientation)
        """
        h_c, w_c = car_crop.shape[:2]

        # ใช้ ROI กลางเป็นหลัก (ลดผลของฉากหลังและกรงตาข่าย)
        cx0 = int(w_c * 0.2)
        cx1 = int(w_c * 0.8)
        cy0 = int(h_c * 0.2)
        cy1 = int(h_c * 0.8)
        roi = car_crop[cy0:cy1, cx0:cx1]

        if roi.size == 0:
            return "Unknown", "Unknown"

        # ลดผลของกรงตาข่ายด้วยการเบลออย่างอ่อนและ morphological closing
        try:
            proc = cv2.medianBlur(roi, 5)
        except Exception:
            proc = roi

        # คำนวณ mask โดยใช้ HSV (เพื่อแยกสีจากเงา/พื้นหลัง)
        hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)
        s_chan = hsv[:, :, 1]
        v_chan = hsv[:, :, 2]
        mask = (s_chan > 25) & (v_chan > 30)

        color_name = self.classify_color_lab(proc, mask)

        # ตรวจหาไฟหน้า/ไฟท้าย โดยดูพื้นที่ล่างของตัวรถ
        orientation = "Unknown"
        lower_roi = car_crop[int(h_c*0.55):int(h_c*0.95), int(w_c*0.15):int(w_c*0.85)]
        if lower_roi.size > 0:
            hsv_lower = cv2.cvtColor(lower_roi, cv2.COLOR_BGR2HSV)
            lower_red1 = np.array([0, 80, 60])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([160, 80, 60])
            upper_red2 = np.array([180, 255, 255])
            m1 = cv2.inRange(hsv_lower, lower_red1, upper_red1)
            m2 = cv2.inRange(hsv_lower, lower_red2, upper_red2)
            red_mask = cv2.bitwise_or(m1, m2)
            red_ratio = np.count_nonzero(red_mask) / red_mask.size

            bright_ratio = np.count_nonzero(hsv_lower[:, :, 2] > 220) / hsv_lower[:, :, 2].size

            if red_ratio > 0.03:
                orientation = "Rear"
            elif bright_ratio > 0.01:
                orientation = "Front"
            else:
                orientation = "Side/Unknown"

        return color_name, orientation

    def run(self):
        # หาก __init__ โหลดโมเดลล้มเหลว ให้แจ้งและหยุด
        if getattr(self, 'init_error', None):
            self.error_signal.emit(self.init_error + "\nโปรดตรวจดูคอนโซลสำหรับ traceback")
            return

        if not os.path.exists(self.video_source) and self.video_source != 0:
            self.error_signal.emit(f"ไม่พบไฟล์วิดีโอที่: {self.video_source}")
            return

        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            self.error_signal.emit("ไม่สามารถเปิดวิดีโอได้ (Check Codec/Path)")
            return

        while self._run_flag:
            success, frame = cap.read()
            if not success:
                break

            try:
                results = self.model(frame, classes=self.vehicle_classes, conf=self.conf, iou=self.iou, verbose=False)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"Inference error: {e}")
                print(tb)
                self.error_signal.emit(f"เกิดข้อผิดพลาดในการรันโมเดล: {e}\nตรวจดูคอนโซลสำหรับรายละเอียด")
                break

            # เก็บกล่องทั้งหมดพร้อมวิเคราะห์สี
            boxes = []
            colors = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    x1c = max(0, x1); y1c = max(0, y1)
                    x2c = min(frame.shape[1] - 1, x2); y2c = min(frame.shape[0] - 1, y2)
                    w = max(0, x2c - x1c); h = max(0, y2c - y1c)
                    area = w * h
                    # กรองวัตถุเล็กเกินไป
                    if area < self.min_area or w < 20 or h < 20:
                        continue
                    boxes.append((x1c, y1c, x2c, y2c))

            # วิเคราะห์สีของแต่ละกล่อง
            for (x1, y1, x2, y2) in boxes:
                car_crop = frame[y1:y2, x1:x2]
                if car_crop.size == 0:
                    colors.append("Unknown")
                    continue
                color_name, orientation = self.analyze_car_crop(car_crop)
                colors.append(color_name)

            # อัปเดต tracker (จะเก็บ age และ counted ในแต่ละ track)
            try:
                new_trks = self.tracker.update(boxes, colors)
            except Exception as e:
                print("Tracker error:", e)
                new_trks = []

            # ยืนยันการนับ: เพิ่ม global count เฉพาะเมื่อ track อายุ >= confirm_frames
            for tid, info in list(self.tracker.tracks.items()):
                if not info.get('counted', False) and info.get('age', 0) >= getattr(self, 'confirm_frames', 3):
                    col = info.get('color', 'Unknown')
                    self.global_color_counts[col] = self.global_color_counts.get(col, 0) + 1
                    info['counted'] = True

            # วาดกรอบสำหรับทุก tracks ปัจจุบัน
            for tid, info in self.tracker.tracks.items():
                bx = info['bbox']
                col = info.get('color', 'Unknown')
                x1, y1, x2, y2 = map(int, bx)
                # color for box depends on detected color (simplified)
                # ใช้สีกรอบตามกลุ่มสีเพื่อความชัดเจน
                c_low = col.lower()
                if 'red' in c_low:
                    box_color = (0, 0, 255)
                elif 'blue' in c_low:
                    box_color = (255, 0, 0)
                elif 'black' in c_low:
                    box_color = (0, 0, 0)
                elif 'white' in c_low or 'silver' in c_low:
                    box_color = (225, 225, 225)
                elif 'gray' in c_low:
                    box_color = (128, 128, 128)
                elif 'yellow' in c_low:
                    box_color = (0, 255, 255)
                elif 'green' in c_low:
                    box_color = (0, 255, 0)
                elif 'orange' in c_low:
                    box_color = (0, 165, 255)
                elif 'purple' in c_low or 'violet' in c_low:
                    box_color = (255, 0, 255)
                else:
                    box_color = (0, 255, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                label = f"ID {tid} {col}"
                t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + t_size[0], y1), box_color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # แสดงสรุปจำนวนรถแบบไม่ซ้ำตามสีที่มุมบนซ้าย
            font = cv2.FONT_HERSHEY_SIMPLEX
            y0 = 30
            sorted_counts = sorted(self.global_color_counts.items(), key=lambda x: -x[1])
            for i, (cname, cnt) in enumerate(sorted_counts):
                text = f"{cname}: {cnt}"
                pos = (10, y0 + i * 25)
                cv2.putText(frame, text, pos, font, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, text, pos, font, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

            self.change_pixmap_signal.emit(frame)

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Color Recognition (Mesh Fence Optimized)")
        self.setGeometry(100, 100, 1200, 800)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        self.video_label = QLabel("กำลังประมวลผลวิดีโอ...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background: #1e1e1e; color: white; font-size: 16px;")
        self.layout.addWidget(self.video_label)

        # ใส่ชื่อไฟล์ของคุณที่นี่
        video_path = 'car.mp4' 
        
        self.thread = VideoThread(video_path)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.error_signal.connect(self.show_error)
        self.thread.start()

    def show_error(self, message):
        QMessageBox.critical(self, "Error", message)

    def update_image(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(self.video_label.width(), 
                                                 self.video_label.height(), 
                                                 Qt.KeepAspectRatio)
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())   
    import sys

        self.next_id = 1
        self.tracks = {}  # id -> {'bbox':(x1,y1,x2,y2), 'lost':0, 'color':None}
        self.max_lost = max_lost
        self.iou_thr = iou_threshold

    @staticmethod
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        interArea = interW * interH
        if interArea == 0:
            return 0.0
        boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
        boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou

    def update(self, detections, colors):
        new_created = []
        if len(self.tracks) == 0:
            for det, col in zip(detections, colors):
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'bbox': det,
                    'lost': 0,
                    'color_votes': {col: 1},
                    'color': col,
                    'age': 1,
                    'counted': False,
                }
                new_created.append((tid, col))
            return new_created

        track_ids = list(self.tracks.keys())
        iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=float)
        for i, tid in enumerate(track_ids):
            tb = self.tracks[tid]['bbox']
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self.iou(tb, det)

        matched_tracks = set()
        matched_dets = set()

        for i in range(len(track_ids)):
            best_j = int(iou_matrix[i].argmax()) if detections else -1
            if best_j >= 0 and iou_matrix[i, best_j] >= self.iou_thr and best_j not in matched_dets:
                tid = track_ids[i]
                self.tracks[tid]['bbox'] = detections[best_j]
                self.tracks[tid]['lost'] = 0
                if 'color_votes' not in self.tracks[tid]:
                    self.tracks[tid]['color_votes'] = {}
                vote_dict = self.tracks[tid]['color_votes']
                vote_dict[colors[best_j]] = vote_dict.get(colors[best_j], 0) + 1
                self.tracks[tid]['color'] = max(vote_dict.items(), key=lambda x: x[1])[0]
                self.tracks[tid]['age'] = self.tracks[tid].get('age', 0) + 1
                matched_tracks.add(tid)
                matched_dets.add(best_j)

        for j, det in enumerate(detections):
            if j in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                'bbox': det,
                'lost': 0,
                'color_votes': {colors[j]: 1},
                'color': colors[j],
                'age': 1,
                'counted': False,
            }
            new_created.append((tid, colors[j]))

        for tid in list(track_ids):
            if tid not in matched_tracks:
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] > self.max_lost:
                    del self.tracks[tid]

        return new_created


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    error_signal = pyqtSignal(str)

    def __init__(self, video_source):
        super().__init__()
        self._run_flag = True
        self.video_source = video_source
        self.model = None
        self.init_error = None
        self.init_traceback = None
        self.conf = 0.25
        self.iou = 0.3
        self.min_area = 200  
        self.vehicle_classes = [2, 3, 5, 7]  

        try:
            print("Loading YOLO model 'yolov8n.pt'...")
            self.model = YOLO('yolov8n.pt')
            print("YOLO model loaded.")
        except Exception as e:
            import traceback
            self.init_error = f"ไม่สามารถโหลดโมเดล YOLO: {e}"
            self.init_traceback = traceback.format_exc()
            print(self.init_error)
            print(self.init_traceback)

        self.tracker = SimpleTracker(max_lost=30, iou_threshold=0.3)
        self.global_color_counts = {}
        self.color_swatches_bgr = {
            'Red': (0, 0, 255),
            'Blue': (255, 0, 0),
            'Green': (0, 255, 0),
            'Yellow': (0, 255, 255),
            'White': (255, 255, 255),
            'Black': (0, 0, 0),
            'Gray': (128, 128, 128),
            'Silver/Light Gray': (192, 192, 192),
            'Orange/Brown': (0, 165, 255),
            'Purple': (128, 0, 128)
        }
        self.color_prototypes_lab = {}
        for name, bgr in self.color_swatches_bgr.items():
            lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
            self.color_prototypes_lab[name] = lab

        self.kmeans_max_samples = 2000
        self.kmeans_clusters = 2
        self.confirm_frames = 1

    def get_color_name(self, hsv_pixel):
        return "Unknown"

    def classify_color_lab(self, bgr_roi, mask=None):
        h, w = bgr_roi.shape[:2]
        if h == 0 or w == 0:
            return "Unknown"

        try:
            proc = cv2.medianBlur(bgr_roi, 5)
        except Exception:
            proc = bgr_roi

        lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)

        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = lab[:, :, 0]
            lab[:, :, 0] = clahe.apply(l)
        except Exception:
            pass

        if mask is None:
            s = hsv[:, :, 1]
            v = hsv[:, :, 2]
            mask = (s > 25) & (v > 30)

        if np.count_nonzero(mask) == 0:
            mask = np.ones((h, w), dtype=bool)

        v_chan = hsv[:, :, 2]
        mask = mask & (v_chan < 245)

        lab_pixels = lab[mask]
        if lab_pixels.size == 0:
            return "Unknown"

        if lab_pixels.shape[0] > self.kmeans_max_samples:
            idx = np.random.choice(lab_pixels.shape[0], self.kmeans_max_samples, replace=False)
            lab_sample = lab_pixels[idx].astype(np.float32)
        else:
            lab_sample = lab_pixels.astype(np.float32)

        k = 1 if lab_sample.shape[0] < 50 else min(self.kmeans_clusters, max(1, lab_sample.shape[0] // 100))

        if k <= 1:
            center = np.mean(lab_sample, axis=0)
        else:
            try:
                lab_sample32 = lab_sample.reshape(-1, 3)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
                flags = cv2.KMEANS_PP_CENTERS
                _, labels, centers = cv2.kmeans(lab_sample32, k, None, criteria, 3, flags)
                labels = labels.reshape(-1)
                counts = np.bincount(labels)
                best = int(np.argmax(counts))
                center = centers[best]
            except Exception:
                center = np.mean(lab_sample, axis=0)

        L, a, b = float(center[0]), float(center[1]), float(center[2])
        chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
        if chroma < 12.0:
            if L > 200:
                return 'White'
            if L < 40:
                return 'Black'
            if L > 150:
                return 'Silver/Light Gray'
            return 'Gray'

        best_name = 'Unknown'
        best_dist = float('inf')
        for name, proto in self.color_prototypes_lab.items():
            d = np.linalg.norm(center - proto)
            if d < best_dist:
                best_dist = d
                best_name = name

        return best_name

    def analyze_car_crop(self, car_crop):
        h_c, w_c = car_crop.shape[:2]

        cx0 = int(w_c * 0.2)
        cx1 = int(w_c * 0.8)
        cy0 = int(h_c * 0.2)
        cy1 = int(h_c * 0.8)
        roi = car_crop[cy0:cy1, cx0:cx1]

        if roi.size == 0:
            return "Unknown", "Unknown"

        try:
            proc = cv2.medianBlur(roi, 5)
        except Exception:
            proc = roi

        hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)
        s_chan = hsv[:, :, 1]
        v_chan = hsv[:, :, 2]
        mask = (s_chan > 25) & (v_chan > 30)

        color_name = self.classify_color_lab(proc, mask)

        orientation = "Unknown"
        lower_roi = car_crop[int(h_c*0.55):int(h_c*0.95), int(w_c*0.15):int(w_c*0.85)]
        if lower_roi.size > 0:
            hsv_lower = cv2.cvtColor(lower_roi, cv2.COLOR_BGR2HSV)
            lower_red1 = np.array([0, 80, 60])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([160, 80, 60])
            upper_red2 = np.array([180, 255, 255])
            m1 = cv2.inRange(hsv_lower, lower_red1, upper_red1)
            m2 = cv2.inRange(hsv_lower, lower_red2, upper_red2)
            red_mask = cv2.bitwise_or(m1, m2)
            red_ratio = np.count_nonzero(red_mask) / red_mask.size

            bright_ratio = np.count_nonzero(hsv_lower[:, :, 2] > 220) / hsv_lower[:, :, 2].size

            if red_ratio > 0.03:
                orientation = "Rear"
            elif bright_ratio > 0.01:
                orientation = "Front"
            else:
                orientation = "Side/Unknown"

        return color_name, orientation

    def run(self):
        if getattr(self, 'init_error', None):
            self.error_signal.emit(self.init_error + "\nโปรดตรวจดูคอนโซลสำหรับ traceback")
            return

        if not os.path.exists(self.video_source) and self.video_source != 0:
            self.error_signal.emit(f"ไม่พบไฟล์วิดีโอที่: {self.video_source}")
            return

        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            self.error_signal.emit("ไม่สามารถเปิดวิดีโอได้ (Check Codec/Path)")
            return

        while self._run_flag:
            success, frame = cap.read()
            if not success:
                break

            try:
                results = self.model(frame, classes=self.vehicle_classes, conf=self.conf, iou=self.iou, verbose=False)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"Inference error: {e}")
                print(tb)
                self.error_signal.emit(f"เกิดข้อผิดพลาดในการรันโมเดล: {e}\nตรวจดูคอนโซลสำหรับรายละเอียด")
                break

            boxes = []
            colors = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    x1c = max(0, x1); y1c = max(0, y1)
                    x2c = min(frame.shape[1] - 1, x2); y2c = min(frame.shape[0] - 1, y2)
                    w = max(0, x2c - x1c); h = max(0, y2c - y1c)
                    area = w * h
                    if area < self.min_area or w < 20 or h < 20:
                        continue
                    boxes.append((x1c, y1c, x2c, y2c))

            for (x1, y1, x2, y2) in boxes:
                car_crop = frame[y1:y2, x1:x2]
                if car_crop.size == 0:
                    colors.append("Unknown")
                    continue
                color_name, orientation = self.analyze_car_crop(car_crop)
                colors.append(color_name)

            try:
                new_trks = self.tracker.update(boxes, colors)
            except Exception as e:
                print("Tracker error:", e)
                new_trks = []

            for tid, info in list(self.tracker.tracks.items()):
                if not info.get('counted', False) and info.get('age', 0) >= getattr(self, 'confirm_frames', 3):
                    col = info.get('color', 'Unknown')
                    self.global_color_counts[col] = self.global_color_counts.get(col, 0) + 1
                    info['counted'] = True

           # วาดกรอบสำหรับทุก tracks ปัจจุบัน
            for tid, info in self.tracker.tracks.items():
                bx = info['bbox']
                col = info.get('color', 'Unknown')
                x1, y1, x2, y2 = map(int, bx)
                
                # เปลี่ยนให้สีกรอบและป้ายข้อความเป็นสีแดงทั้งหมด (BGR: 0, 0, 255)
                box_color = (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                label = f"ID {tid} {col}"
                t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + t_size[0], y1), box_color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y0 = 30
            sorted_counts = sorted(self.global_color_counts.items(), key=lambda x: -x[1])
            for i, (cname, cnt) in enumerate(sorted_counts):
                text = f"{cname}: {cnt}"
                pos = (10, y0 + i * 25)
                cv2.putText(frame, text, pos, font, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, text, pos, font, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

            self.change_pixmap_signal.emit(frame)

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Color Recognition (Mesh Fence Optimized)")
        self.setGeometry(100, 100, 1200, 800)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        self.video_label = QLabel("กำลังประมวลผลวิดีโอ...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background: #1e1e1e; color: white; font-size: 16px;")
        self.layout.addWidget(self.video_label)

        video_path = 'car.mp4' 
        
        self.thread = VideoThread(video_path)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.error_signal.connect(self.show_error)
        self.thread.start()

    def show_error(self, message):
        QMessageBox.critical(self, "Error", message)

    def update_image(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(self.video_label.width(), 
                                                 self.video_label.height(), 
                                                 Qt.KeepAspectRatio)
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())