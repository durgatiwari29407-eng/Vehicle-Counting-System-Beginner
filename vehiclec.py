import cv2
from ultralytics import YOLO
from collections import defaultdict

# Load YOLO model
model = YOLO("yolo11m.pt")

# Get class names
class_names = model.names

# Open video
cap = cv2.VideoCapture("car.mp4")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Store previous positions of vehicles
previous_positions = {}

# Store IDs of already counted vehicles
crossed_ids = set()

# Direction counters
up_count = 0
down_count = 0

# Vehicle class counters
up_class_counts = defaultdict(int)
down_class_counts = defaultdict(int)

# Vehicle class IDs in COCO
vehicle_classes = [2, 3, 5, 7]

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Get frame dimensions
    height, width = frame.shape[:2]

    # Set horizontal counting line
    line_y_ref = int(height * 0.55)

    # YOLO object tracking
    results = model.track(
        frame,
        persist=True,
        tracker="botsort.yaml",
        classes=vehicle_classes,
        verbose=False
    )

    # Draw red counting line
    cv2.line(
        frame,
        (0, line_y_ref),
        (width, line_y_ref),
        (0, 0, 255),
        3
    )

    # Check whether tracking IDs are available
    if results[0].boxes is not None and results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()

        track_ids = results[0].boxes.id.int().cpu().tolist()

        class_indices = results[0].boxes.cls.int().cpu().tolist()

        confidences = results[0].boxes.conf.cpu().tolist()

        # Process each detected vehicle
        for box, track_id, class_idx, conf in zip(
            boxes, track_ids, class_indices, confidences
        ):

            # Get bounding box coordinates
            x1, y1, x2, y2 = map(int, box)

            # Calculate centre point
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Get vehicle class name
            class_name = class_names[class_idx]

            # Draw centre point
            cv2.circle(
                frame,
                (cx, cy),
                4,
                (0, 0, 255),
                -1
            )

            # Check vehicle direction
            if track_id in previous_positions:

                previous_y = previous_positions[track_id]

                if track_id not in crossed_ids:

                    # Top to bottom
                    if previous_y < line_y_ref and cy >= line_y_ref:

                        down_count += 1
                        down_class_counts[class_name] += 1
                        crossed_ids.add(track_id)

                    # Bottom to top
                    elif previous_y > line_y_ref and cy <= line_y_ref:

                        up_count += 1
                        up_class_counts[class_name] += 1
                        crossed_ids.add(track_id)

            # Update previous position
            previous_positions[track_id] = cy

            # Display tracking ID and class
            label = f"ID: {track_id} {class_name} {conf:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

    # Display direction counts
    cv2.putText(
        frame,
        f"Down: {down_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Up: {up_count}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display total count
    total_count = up_count + down_count

    cv2.putText(
        frame,
        f"Total Vehicles: {total_count}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # Display video
    cv2.imshow("YOLO Vehicle Detection & Counting", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()


print("Vehicle Counting Results")
print("------------------------")
print("Upward Vehicles:", up_count)
print("Downward Vehicles:", down_count)
print("Total Vehicles:", up_count + down_count)

print("Upward Class Counts:", dict(up_class_counts))
print("Downward Class Counts:", dict(down_class_counts))