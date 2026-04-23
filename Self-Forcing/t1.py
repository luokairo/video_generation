import cv2

video_path = "/Users/kairoliu/Downloads/An ultra-fast disorienting hyperlapse photograph capturing a car racing through a tunnel, transition-0.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("无法打开视频")
    exit()

frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
duration = frame_count / fps if fps > 0 else 0

print(f"帧数: {frame_count}")
print(f"FPS: {fps}")
print(f"时长: {duration:.2f} 秒")

cap.release()