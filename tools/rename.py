
import os


# 只处理视频文件（假设后缀为.mp4，可根据实际情况添加其他格式）
def rename_dir(dir_):
    video_extensions = ('.mp4', '.mov', '.avi', '.mkv')
    videos = [
        f for f in os.listdir(f"./{dir_}") 
        if os.path.isfile(os.path.join(f"./{dir_}", f))  # 只处理文件（排除子目录）
        and f.lower().endswith(video_extensions)    # 只处理视频格式
    ]

    # 按文件名排序（确保顺序一致）
    videos_sorted = sorted(videos)

    # 重命名，避免覆盖（若担心已有movie_xxx.mp4，可先检查或加前缀）
    for idx, movie in enumerate(videos_sorted):
        idx += 0
        old_path = os.path.join(f"./{dir_}", movie)
        new_name = f"movie_{idx}.mp4"
        new_path = os.path.join(f"./{dir_}", new_name)
        
        # 避免覆盖已有文件（若存在则跳过或加后缀）
        if os.path.exists(new_path):
            new_name = f"movie_{idx}_dup.mp4"
            new_path = os.path.join(f"./{dir_}", new_name)
        
        os.rename(old_path, new_path)
        print(f"重命名: {movie} -> {new_name}")
rename_dir('./source_video')