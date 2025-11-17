import cv2
import argparse

def rotate_video(input_path, output_path, rotation_angle):
    """
    旋转视频并保存
    
    参数:
    input_path (str): 输入视频文件路径
    output_path (str): 输出视频文件路径
    rotation_angle (int): 旋转角度，只能是90, 180, 270
    """
    # 打开输入视频
    cap = cv2.VideoCapture(input_path)
    
    # 检查视频是否成功打开
    if not cap.isOpened():
        print(f"无法打开视频文件: {input_path}")
        return
    
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 根据旋转角度确定输出视频的尺寸
    if rotation_angle in (90, 270):
        out_width, out_height = height, width
    else:  # 0或180度
        out_width, out_height = width, height
    
    # 定义编码器并创建VideoWriter对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))
    
    # 确定旋转方式
    rotate_code = None
    if rotation_angle == 90:
        rotate_code = cv2.ROTATE_90_CLOCKWISE
    elif rotation_angle == 180:
        rotate_code = cv2.ROTATE_180
    elif rotation_angle == 270:
        rotate_code = cv2.ROTATE_90_COUNTERCLOCKWISE
    else:
        print("不支持的旋转角度，只能是90, 180, 270度")
        return
    
    # 处理每一帧
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 旋转帧
        rotated_frame = cv2.rotate(frame, rotate_code)
        
        # 写入输出视频
        out.write(rotated_frame)
        
        # 显示进度
        frame_count += 1
        if frame_count % 10 == 0:  # 每10帧显示一次进度
            progress = (frame_count / total_frames) * 100
            print(f"处理进度: {progress:.2f}%", end='\r')
    
    print("\n视频处理完成!")
    
    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='旋转MP4视频文件')
    parser.add_argument('input', help='输入视频文件路径')
    parser.add_argument('output', help='输出视频文件路径')
    parser.add_argument('angle', type=int, help='旋转角度 (90, 180, 270)')
    
    args = parser.parse_args()
    
    # 调用函数旋转视频
    rotate_video(args.input, args.output, args.angle)
