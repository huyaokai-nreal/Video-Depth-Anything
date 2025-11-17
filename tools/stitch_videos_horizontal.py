import cv2
import numpy as np
import argparse

def stitch_videos_horizontal(video1_path, video2_path, output_path, fps=None):
    """
    将两个视频横向拼接
    
    参数:
    video1_path (str): 第一个视频路径
    video2_path (str): 第二个视频路径
    output_path (str): 输出视频路径
    fps (float, optional): 输出视频帧率，默认为使用第一个视频的帧率
    """
    # 打开两个视频
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    
    # 检查视频是否成功打开
    if not cap1.isOpened():
        print(f"无法打开视频文件: {video1_path}")
        return
    if not cap2.isOpened():
        print(f"无法打开视频文件: {video2_path}")
        return
    
    # 获取视频属性
    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)
    frame_count1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 确定输出视频帧率
    if fps is None:
        fps = fps1
        print(f"使用第一个视频的帧率: {fps:.2f} FPS")
    
    # 获取第一个帧来确定尺寸
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()
    
    if not ret1 or not ret2:
        print("无法读取视频帧")
        return
    
    # 重置视频读取指针到开头
    cap1.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # 获取视频帧尺寸
    height1, width1 = frame1.shape[:2]
    height2, width2 = frame2.shape[:2]
    
    # 确定输出视频的高度（取两个视频高度的最大值）
    output_height = max(height1, height2)
    
    # 计算每个视频的缩放比例，使它们的高度一致
    scale1 = output_height / height1
    scale2 = output_height / height2
    
    # 计算缩放后的宽度
    new_width1 = int(width1 * scale1)
    new_width2 = int(width2 * scale2)
    
    # 输出视频的总宽度
    output_width = new_width1 + new_width2
    
    # 定义编码器并创建VideoWriter对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
    
    # 确定要处理的总帧数（取两个视频中较少的帧数）
    total_frames = min(frame_count1, frame_count2)
    print(f"总帧数: {total_frames}, 输出尺寸: {output_width}x{output_height}")
    
    # 处理每一帧
    for i in range(total_frames):
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        
        if not ret1 or not ret2:
            print(f"处理到第 {i} 帧时出错")
            break
        
        # 调整两个帧的大小，使它们高度一致
        frame1_resized = cv2.resize(frame1, (new_width1, output_height))
        frame2_resized = cv2.resize(frame2, (new_width2, output_height))
        
        # 横向拼接
        combined_frame = np.hstack((frame1_resized, frame2_resized))
        
        # 写入输出视频
        out.write(combined_frame)
        
        # 显示进度
        if i % 10 == 0 or i == total_frames - 1:
            progress = (i / total_frames) * 100
            print(f"处理进度: {progress:.2f}%", end='\r')
    
    print("\n视频拼接完成!")
    
    # 释放资源
    cap1.release()
    cap2.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='将两个视频横向拼接')
    parser.add_argument('video1', help='第一个视频文件路径')
    parser.add_argument('video2', help='第二个视频文件路径')
    parser.add_argument('output', help='输出视频文件路径')
    parser.add_argument('--fps', type=float, help='输出视频帧率，默认使用第一个视频的帧率')
    
    args = parser.parse_args()
    
    # 调用函数拼接视频
    stitch_videos_horizontal(args.video1, args.video2, args.output, args.fps)
    