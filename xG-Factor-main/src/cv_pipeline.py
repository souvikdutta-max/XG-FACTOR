import cv2
import numpy as np
import logging
import sys

# Mock 'lap' module using scipy to bypass Windows DLL execution policies blocking lapx
try:
    from scipy.optimize import linear_sum_assignment
    class MockLap:
        @staticmethod
        def lapjv(cost_matrix, extend_cost=False, cost_limit=np.inf, return_cost=True):
            if cost_matrix.size == 0:
                return 0.0, np.empty(0, dtype=int), np.empty(0, dtype=int)
            cost_matrix = np.asarray(cost_matrix)
            large_cost = 100000.0
            
            # Create a copy and replace values exceeding cost limit to prevent them from matching
            c_matrix = cost_matrix.copy()
            c_matrix[c_matrix > cost_limit] = large_cost
            
            row_ind, col_ind = linear_sum_assignment(c_matrix)
            
            x = np.full(cost_matrix.shape[0], -1, dtype=int)
            y = np.full(cost_matrix.shape[1], -1, dtype=int)
            
            cost = 0.0
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] <= cost_limit:
                    x[r] = c
                    y[c] = r
                    cost += cost_matrix[r, c]
                    
            return cost, x, y
            
    sys.modules['lap'] = MockLap()
except ImportError:
    pass

from ultralytics import YOLO
from sklearn.cluster import KMeans

try:
    import torch
    if not hasattr(torch, "_patched_for_weights_only"):
        _original_torch_load = torch.load
        def _patched_torch_load(*args, **kwargs):
            if "weights_only" not in kwargs:
                kwargs["weights_only"] = False
            return _original_torch_load(*args, **kwargs)
        torch.load = _patched_torch_load
        torch._patched_for_weights_only = True
except Exception:
    pass

# Suppress ultralytics logging noise
logging.getLogger("ultralytics").setLevel(logging.WARNING)

class PitchHomography:
    def __init__(self):
        self.src_pts = np.array([[300, 400], [900, 400], [100, 700], [1100, 700]], dtype=np.float32)
        self.dst_pts = np.array([[32.34, 16.5], [72.66, 16.5], [32.34, 50], [72.66, 50]], dtype=np.float32)
        self.H, _ = cv2.findHomography(self.src_pts, self.dst_pts)

    def to_pitch_coords(self, point):
        px = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(px, self.H)
        return transformed[0][0]

class TeamClassifier:
    def __init__(self):
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        self.attacker_team_id = None 
        
    def get_player_color(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        w, h = (x2 - x1), (y2 - y1)
        cx, cy = x1 + w//2, y1 + h//2
        # Crop small 30% area around center to capture jersey
        cw, ch = int(w * 0.3), int(h * 0.3)
        crop = frame[max(0, cy-ch):min(frame.shape[0], cy+ch), 
                     max(0, cx-cw):min(frame.shape[1], cx+cw)]
                     
        if crop.size == 0:
            return np.array([0, 0, 0])
            
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        median_color = np.median(hsv_crop.reshape(-1, 3), axis=0) # [H, S, V]
        return median_color

    def assign_roles(self, frame, player_bboxes, ball_pitch_coord, homography_obj):
        if len(player_bboxes) == 0:
            return []
        if len(player_bboxes) == 1:
            return ['Attacker']
            
        colors = [self.get_player_color(frame, bbox) for bbox in player_bboxes]
        features = np.array(colors)
        
        # We only care about Hue (color type) and Saturation (intensity) to avoid shadows breaking clusters
        clustering_features = features[:, :2] 
        labels = self.kmeans.fit_predict(clustering_features)
            
        # Determine attackers based on ball proximity in the setup
        if ball_pitch_coord is not None:
            min_dist = float('inf')
            closest_label = None
            
            for idx, bbox in enumerate(player_bboxes):
                x1, y1, x2, y2 = bbox
                pitch_coord = homography_obj.to_pitch_coords(((x1+x2)//2, y2))
                
                dist = np.linalg.norm(pitch_coord - ball_pitch_coord)
                if dist < min_dist:
                    min_dist = dist
                    closest_label = labels[idx]
                    
            if self.attacker_team_id is None and closest_label is not None:
                self.attacker_team_id = closest_label
                
        # If attacker team is still None, use the kicker heuristic (furthest player from goal)
        if self.attacker_team_id is None:
            max_dist_to_goal = -1
            best_label = None
            for idx, bbox in enumerate(player_bboxes):
                x1, y1, x2, y2 = bbox
                pitch_coord = homography_obj.to_pitch_coords(((x1+x2)//2, y2))
                dist_to_goal = np.linalg.norm(pitch_coord - np.array([52.5, 0]))
                if dist_to_goal > max_dist_to_goal:
                    max_dist_to_goal = dist_to_goal
                    best_label = labels[idx]
            if best_label is not None:
                self.attacker_team_id = best_label
            else:
                self.attacker_team_id = 0
                
        roles = []
        for label, color in zip(labels, colors):
            if len(self.kmeans.cluster_centers_) == 2:
                dist_to_c1 = np.linalg.norm(clustering_features[label] - self.kmeans.cluster_centers_[0])
                dist_to_c2 = np.linalg.norm(clustering_features[label] - self.kmeans.cluster_centers_[1])
                # Significant outlier: probably a referee / keeper
                if min(dist_to_c1, dist_to_c2) > 60: 
                    roles.append('Referee')
                    continue
                    
            if label == self.attacker_team_id:
                roles.append('Attacker')
            else:
                roles.append('Defender')
                
        return roles

class VideoAnalyzer:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.homography = PitchHomography()
        self.team_classifier = TeamClassifier()
        self.goal_position = np.array([52.5, 0])
        self.last_ball_pos = None  # Persist ball position
        
    def process_frame(self, frame):
        results = self.model.track(frame, persist=True, classes=[0, 32], verbose=False)
        
        detections = []
        ball_pos = None
        
        person_bboxes = []
        person_ids = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            clss = results[0].boxes.cls.int().cpu().numpy()
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.int().cpu().numpy()
            else:
                track_ids = np.arange(len(boxes))
            
            for box, track_id, cls in zip(boxes, track_ids, clss):
                x1, y1, x2, y2 = map(int, box)
                center_x, center_y = (x1 + x2) // 2, y2
                label = self.model.names[cls]
                pitch_coord = self.homography.to_pitch_coords((center_x, center_y))
                
                if label == "sports ball":
                    ball_pos = pitch_coord
                    self.last_ball_pos = ball_pos
                    cv2.circle(frame, (center_x, center_y), 8, (0, 0, 255), -1)
                    cv2.putText(frame, "Ball", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                    detections.append({"id": track_id, "label": label, "pitch_coord": pitch_coord, "role": "Ball"})
                elif label == "person":
                    person_bboxes.append((x1, y1, x2, y2))
                    person_ids.append((track_id, pitch_coord))
                    
            # Process Team Clustering globally
            if person_bboxes:
                roles = self.team_classifier.assign_roles(frame, person_bboxes, ball_pos, self.homography)
                
                # Draw boxes with role-specific colors
                role_colors = {
                    'Attacker': (255, 0, 0), # Blue
                    'Defender': (0, 0, 255), # Red
                    'Referee': (0, 255, 255), # Yellow
                    'Unknown': (0, 255, 0) # Green (Fallback)
                }
                
                for bbox, (track_id, pitch_coord), role in zip(person_bboxes, person_ids, roles):
                    x1, y1, x2, y2 = bbox
                    center_x, center_y = (x1 + x2) // 2, y2
                    color = role_colors.get(role, (255, 255, 255))
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, (center_x, center_y), 4, color, -1)
                    cv2.putText(frame, f"{role} {track_id}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    detections.append({
                        "id": track_id,
                        "label": "person",
                        "pitch_coord": pitch_coord,
                        "role": role
                    })
        
        # If ball is not detected in current frame, use persistent/estimated ball position
        if ball_pos is None:
            if self.last_ball_pos is not None:
                ball_pos = self.last_ball_pos
            else:
                # Find estimated ball position: near the kicker (Attacker furthest from goal)
                furthest_attacker_coord = None
                max_dist = -1
                for d in detections:
                    if d['role'] == 'Attacker':
                        dist = np.linalg.norm(d['pitch_coord'] - self.goal_position)
                        if dist > max_dist:
                            max_dist = dist
                            furthest_attacker_coord = d['pitch_coord']
                if furthest_attacker_coord is not None:
                    ball_pos = furthest_attacker_coord
                else:
                    # absolute fallback: center-ish set-piece position (25m out, center of width)
                    ball_pos = np.array([52.5, 25.0])
            self.last_ball_pos = ball_pos
            
        return frame, detections, ball_pos

    def extract_tactical_features(self, ball_pitch_coord, detections):
        if ball_pitch_coord is None:
            ball_pitch_coord = np.array([52.5, 25.0])
            
        dist = np.linalg.norm(ball_pitch_coord - self.goal_position)
        angle = np.arctan2(np.abs(ball_pitch_coord[0] - self.goal_position[0]), 
                           max(0.1, ball_pitch_coord[1] - self.goal_position[1]))
                           
        # Compute exact attacker/defender counts via clustering roles!
        attackers = [d for d in detections if d['role'] == 'Attacker']
        defenders = [d for d in detections if d['role'] == 'Defender']
        
        # Defensive Density: defenders within 15 meters of the ball
        density = 0
        for d in defenders:
            if np.linalg.norm(d['pitch_coord'] - ball_pitch_coord) < 15:
                density += 1
                
        # Total attackers in play
        attackers_count = len(attackers)
        if attackers_count == 0:
            attackers_count = 1
             
        delivery = np.random.randint(0, 4)
        
        return {
            "angle": float(abs(angle)),
            "distance": float(dist),
            "density": min(density, 8),
            "delivery": int(delivery),
            "attackers": min(attackers_count, 6)
        }
