import cv2
import os
import argparse
from natsort import natsorted

def pngs_to_video(image_folder, output_video, fps=30):
    """
    将文件夹中的PNG图像转换为视频
    
    参数:
    image_folder (str): 包含PNG图像的文件夹路径
    output_video (str): 输出视频文件路径
    fps (int): 视频帧率，默认为30
    """
    # 获取文件夹中所有PNG文件并按自然顺序排序
    png_files = [f for f in os.listdir(image_folder) if f.endswith('.png')]
    png_files = natsorted(png_files)  # 按自然顺序排序（如1.png, 2.png, ..., 10.png）
    
    if not png_files:
        print(f"错误：在 {image_folder} 中未找到PNG文件")
        return
    
    # 读取第一张图片获取尺寸
    first_image_path = os.path.join(image_folder, png_files[0])
    frame = cv2.imread(first_image_path)
    if frame is None:
        print(f"错误：无法读取图片 {first_image_path}")
        return
    
    height, width, layers = frame.shape
    
    # 定义编码器并创建VideoWriter对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 生成MP4格式
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # 遍历所有图片并写入视频
    total_frames = len(png_files)
    for i, file in enumerate(png_files):
        img_path = os.path.join(image_folder, file)
        frame = cv2.imread(img_path)
        
        if frame is None:
            print(f"警告：无法读取图片 {img_path}，已跳过")
            continue
        
        # 确保图像尺寸与视频尺寸一致
        if frame.shape[0] != height or frame.shape[1] != width:
            frame = cv2.resize(frame, (width, height))
        
        out.write(frame)
        
        # 显示进度
        if (i + 1) % 10 == 0 or (i + 1) == total_frames:
            progress = ((i + 1) / total_frames) * 100
            print(f"处理进度: {progress:.2f}% ({i + 1}/{total_frames})", end='\r')
    
    print("\n视频生成完成！")
    
    # 释放资源
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='将文件夹中的PNG图像转换为视频')
    parser.add_argument('input_folder', help='包含PNG图像的文件夹路径')
    parser.add_argument('output_video', help='输出视频文件路径（如output.mp4）')
    parser.add_argument('--fps', type=int, default=30, help='视频帧率，默认为30')
    
    args = parser.parse_args()
    
    # 调用函数生成视频
    pngs_to_video(args.input_folder, args.output_video, args.fps)
    