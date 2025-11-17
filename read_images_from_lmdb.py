import json
import cv2,os
from nreal_data_tool import LmdbClient
import glob
from typing import Optional

def read_images_from_lmdb(meta_path):
    # 读取JSON文件内容
    with open(meta_path, 'r') as f:
        meta_data = json.load(f)
    
    # 提取lmdb_path和file_name_list
    lmdb_path = meta_data.get('lmdb_path')
    file_name_list = meta_data.get('file_name_list')['movie_100']
    
    # 初始化LMDB客户端
    lmdb_client = LmdbClient('unchanged')
    save_root = '/data/AI_DATA/byzhou/datasets/mono_depth/depth_raw_seq_data'
    os.makedirs(os.path.join(save_root, 'movie_100', 'image'), exist_ok=True)
    for file_name in file_name_list:
        if 'disp' in file_name:
            continue
        key = lmdb_path + ':' + file_name
        img = lmdb_client.get(key)
        cv2.imwrite(os.path.join(save_root, 'movie_100', 'image', file_name.split('/')[-1]+'.png'), img)
    png_to_mp4(
        image_folder=os.path.join(save_root, 'movie_100', 'image'),
        output_file="/home/ykhu/workspace/Video-Depth-Anything/source_video/movie_100.mp4",
        fps=30,  # 24帧/秒
        )
    
def png_to_mp4(image_folder="", 
               output_file = "output.mp4", 
               fps: int = 30, 
               sort_images = True):
    """
    将文件夹中的PNG图像序列转换为MP4视频
    
    参数:
        image_folder: 包含PNG图像的文件夹路径
        output_file: 输出MP4文件的路径和名称
        fps: 视频的帧率(每秒帧数)
        sort_images: 是否按文件名排序图像
    """
    # 获取文件夹中所有PNG图像的路径
    image_paths = glob.glob(os.path.join(image_folder, "*.png"))
    
    if not image_paths:
        raise ValueError(f"在文件夹 {image_folder} 中未找到PNG图像")
    
    # 按文件名排序图像(默认按字母数字顺序)
    if sort_images:
        image_paths.sort()
    
    # 读取第一张图像获取尺寸信息
    first_image = cv2.imread(image_paths[0])
    if first_image is None:
        raise IOError(f"无法读取图像: {image_paths[0]}")
    
    # 获取图像尺寸
    height, width = first_image.shape[:2]
    
    # 定义视频编码器和创建VideoWriter对象
    # 使用H.264编码器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        raise IOError(f"无法创建视频文件: {output_file}")
    
    # 遍历所有图像并写入视频
    total_images = len(image_paths)
    for i, image_path in enumerate(image_paths):
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            print(f"警告: 无法读取图像 {image_path}，已跳过")
            continue
        
        # 写入视频
        video_writer.write(img)
        
        # 显示进度
        if (i + 1) % 100 == 0 or (i + 1) == total_images:
            print(f"已处理 {i + 1}/{total_images} 张图像")
    
    # 释放资源
    video_writer.release()
    cv2.destroyAllWindows()
    
    print(f"视频已成功保存至: {output_file}")


'''使用方法，替换全局movie_0,可以从lmdb中读取图片保存，然后整合为mp4'''
read_images_from_lmdb("/data/AI_DATA/byzhou/datasets/mono_depth/seq_test_data/movie_100.json")
