from ultralytics import YOLO

 # load an official model
model = YOLO("yolo26n-pose.pt") 

# Pose estimation
# results = model.predict("videos/vid1.mp4", save=True, show=True)

# Pose estimation + object tracking
results = model.track("videos/vid9.mp4", save=True, show=True, persist=True)

# # Access the results
# for result in results:
#     xy = result.keypoints.xy  # x and y coordinates
#     xyn = result.keypoints.xyn  # normalized
#     kpts = result.keypoints.data  # x, y, visibility (if available)
