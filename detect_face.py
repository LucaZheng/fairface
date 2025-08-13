import cv2
import mediapipe as mp
import numpy as np
import torch
from processes.fairface.fairface_model import ff_race_classification
from processes.mediapipe.mediapipe_util import mediapipe_init, return_face_feature_areas
from processes.dff.dff_process import visualize_image, draw_legend_on_frame
import processes.dff.dff_process as dff_process
from processes.llm.async_llm_processor import AsyncFaceAnalysisLLM
from processes.dff.deep_feature_factorization import DeepFeatureFactorization
from processes.constant import fixed_colors, race_labels, FACE_MESH_REGION_INDICES
from processes.utils.visualization_utils import draw_face_box, draw_label, process_visualization, process_raw_dff_visualization
from processes.utils.color_analyzer import ColorAnalyzer
from processes.llm.llm_analyzer import analyze_regions_with_llm
from processes.utils.visualization_utils import process_visualization, process_raw_dff_visualization

# ------Hyper params------

WINDOW_NAME = 'Face Detection'

# cam settings
cam = 1 # default camera number
video = "demos/demo.mp4"
if_record = False
face_detection_confidence = 0.9
max_num_faces = 1 # max faces to detect per frame

# dff settings
if_region_areas = True # add facial region areas
draw_region_lines = False # draw region lines on face
n_components = 4 # default 7
image_weight = 0.8 # color transparency
concept_explaination = 0.8 # filter unimportant concepts default 0.6
region_fill_threshold=0.8
frame_learn = 20 # number of frames to learn region colors
total_frame_learn = frame_learn * 5 # total frames to learn region colors, used for main color history

# llm settings
enable_llm = True  # enable LLM feature
llm_model_path = "C:/Users/Luca/.cache/huggingface/hub/models--TheBloke--phi-2-GGUF/snapshots/5a454d977c6438bb9fb2df233c8ca70f21c87420/phi-2.Q4_K_M.gguf"

# ------ Initializations ------
# Runs when region areas = True
frame_count = 0
color_analyzer = ColorAnalyzer(frame_learn=frame_learn, total_frame_learn=total_frame_learn)

# Load the models
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = ff_race_classification(device=device)
dff = DeepFeatureFactorization(model=model, target_layer=model.layer4, # default layer4 
                                   computation_on_concepts=model.fc)

# Initialize LLM processor if enabled
llm_processor = AsyncFaceAnalysisLLM(model_path=llm_model_path) if enable_llm else None

# Mediapipe face detection initialization
mp_face_detection, mp_drawing = mediapipe_init()
QUIT_KEY = ord('q')  # Press 'q' to quit

# ------ Main Loop ------

cap = cv2.VideoCapture(cam) #cam or video
mp_face_mesh = mp.solutions.face_mesh
with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=face_detection_confidence) as face_detection, \
     mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False) as face_mesh:
    if if_record:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) 
        if fps <= 0: 
            print("[WARNING] Invalid FPS detected, using default 30")
            fps = 30
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('output.avi', fourcc, fps, (frame_width, frame_height))

    print("Video opened:", cap.isOpened())
    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            print("Camera not available")
            break
        ih, iw, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb)

        # detect if same person
        face_changed, reason = dff_process.check_face_change(
            face_bbox=results.detections[0].location_data.relative_bounding_box if results.detections else None,
            frame_shape=frame.shape
        )
        
        if face_changed:
            print(f"[INFO] New face detected: {reason}")
            # reset color analyzer
            color_analyzer.reset()
            
        if results.detections:
            bboxes = [d.location_data.relative_bounding_box for d in results.detections]
            centers = np.array([
                [bbox.xmin * iw + bbox.width * iw / 2, bbox.ymin * ih + bbox.height * ih / 2]
                for bbox in bboxes
            ])
            frame_center = np.array([iw / 2, ih / 2])
            dists = np.linalg.norm(centers - frame_center, axis=1)
            indices = np.argsort(dists)[:max_num_faces]
            for i in indices:
                bbox = bboxes[i]
                x, y, w, h = int(bbox.xmin * iw), int(bbox.ymin * ih), int(bbox.width * iw), int(bbox.height * ih)
                cx = int(x + w / 2)
                cy = int(y + h * 0.5)
                box_size = int(max(w, h) * 1.4)
                x1_square = max(cx - box_size // 2, 0)
                y1_square = max(cy - box_size // 2, 0)
                x2_square = min(cx + box_size // 2, iw)
                y2_square = min(cy + box_size // 2, ih)
                face_crop_square = frame[y1_square:y2_square, x1_square:x2_square]
                if face_crop_square.size == 0:
                    print(f"[WARNING] Empty face crop for detection {i}: coordinates out of bounds ({x1_square}, {y1_square}), ({x2_square}, {y2_square})")
                    continue
                face_crop_rgb = cv2.cvtColor(face_crop_square, cv2.COLOR_BGR2RGB)
                try:
                    h, w = face_crop_rgb.shape[:2]
                    results = face_mesh.process(face_crop_rgb)
                    region_points = {}
                    face_landmarks = None
                    label = None  
                    concept_labels = None  
                    
                    if not results.multi_face_landmarks:
                        print("[WARNING] Face detected but no landmarks found, skipping frame")
                        continue
                    face_landmarks = results.multi_face_landmarks[0]
                    for landmarks in results.multi_face_landmarks:
                        for region_name, indices in FACE_MESH_REGION_INDICES.items():
                            pts = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)) for i in indices]
                            region_points[region_name] = pts

                    # ------ Show region areas ------
                    if if_region_areas:
                        region_masks = return_face_feature_areas(face_crop_rgb, face_landmarks=face_landmarks)
                        # initialize color analyzer buffers
                        if color_analyzer.region_color_buffers is None:
                            color_analyzer.initialize_buffers(region_masks.keys())
                        
                        # dff process
                        result = visualize_image(
                            model=model, dff=dff, img_source=face_crop_rgb, labels=race_labels,
                            n_components=n_components, concept_explaination=concept_explaination,
                            image_weight=image_weight, device=device, draw_region_lines=draw_region_lines,
                            region_fill_mode=True, region_fill_threshold=region_fill_threshold,
                            region_masks=region_masks, region_points=region_points,
                            region_main_colors=color_analyzer.region_main_colors
                        )
                        
                        if result is not None and len(result) == 4:
                            visualization, label, concept_labels, best_concept_colors = result
                            color_analyzer.record_colors(best_concept_colors)
                        else:
                            visualization, label, concept_labels = result[:3]
                            best_concept_colors = {}
                            
                        # update frame count and  color distribution
                        color_analyzer.update_face_frame_count()
                        updated = color_analyzer.analyze_color_distribution()
                        
                        # LLM interaction if color analized finished
                        if enable_llm and updated:
                            analyze_regions_with_llm(
                                color_analyzer=color_analyzer,
                                fixed_colors=fixed_colors,
                                race_labels=race_labels,
                                llm_processor=llm_processor,
                                label=label
                            )
                        
                        # process dff visualization on video feed
                        blended = process_visualization(
                            visualization=visualization,
                            face_crop_square=face_crop_square,
                            region_masks=region_masks,
                            region_main_colors=color_analyzer.region_main_colors,
                            image_weight=image_weight
                        )
                        
                        # update video feed
                        frame[y1_square:y2_square, x1_square:x2_square] = blended

                    # ------ Raw DFF Visualization ------
                    else:
                        visualization, label, concept_labels, concept_mask = visualize_image(
                            model=model, dff=dff, img_source=face_crop_rgb, labels=race_labels,
                            n_components=n_components, concept_explaination=concept_explaination,
                            image_weight=image_weight, device=device, region_fill_mode=False,
                            draw_region_lines=draw_region_lines,
                            region_points=region_points,
                            region_main_colors=color_analyzer.region_main_colors
                        )
                        
                        # process dff visualization on video feed
                        blended = process_raw_dff_visualization(
                            visualization=visualization,
                            face_crop_square=face_crop_square,
                            concept_mask=concept_mask
                        )
                        
                        # update video feed
                        frame[y1_square:y2_square, x1_square:x2_square] = blended

                except Exception as e:
                    print(f"[ERROR] during visualize_image: {e}")
                
                
                # visualize bounding box
                draw_face_box(frame, (x1_square, y1_square, x2_square, y2_square))
                
                # visualize lables
                if label:
                    draw_label(frame, label, (x1_square, y1_square))
                if i == 0 and concept_labels:
                    draw_legend_on_frame(frame, concept_labels)
        
        if if_record:
            out.write(frame)
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(5) & 0xFF == QUIT_KEY:
            break

cap.release()
if if_record:
    out.release()

if enable_llm and llm_processor is not None:
    print("\nShutting down LLM processor...")
    llm_processor.shutdown()

cv2.destroyAllWindows()
cv2.waitKey(1)
exit()



