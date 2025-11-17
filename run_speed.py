# Copyright (2025) Bytedance Ltd. and/or its affiliates 

# Licensed under the Apache License, Version 2.0 (the "License"); 
# you may not use this file except in compliance with the License. 
# You may obtain a copy of the License at 

#     http://www.apache.org/licenses/LICENSE-2.0 

# Unless required by applicable law or agreed to in writing, software 
# distributed under the License is distributed on an "AS IS" BASIS, 
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. 
# See the License for the specific language governing permissions and 
# limitations under the License. 
import argparse
import numpy as np
import os
import torch
import multiprocessing as mp
from functools import partial
import glob
import cv2

from video_depth_anything.video_depth import VideoDepthAnything
from utils.dc_utils import read_video_frames, save_video

# 支持的视频文件扩展名
SUPPORTED_VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.mpeg', '.mpg')

def is_video_file(file_path):
    """判断文件是否为视频文件"""
    return file_path.lower().endswith(SUPPORTED_VIDEO_EXTENSIONS)

# 单个视频处理函数（每个进程运行）
def process_single_video(video_path, args, gpu_id):
    """处理单个视频，绑定到指定GPU"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # 绑定当前进程到指定GPU
    DEVICE = f'cuda:0' if torch.cuda.is_available() else 'cpu'  # 进程内只看到绑定的GPU

    # 模型配置
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    }

    # 加载模型（每个进程独立加载）
    video_depth_anything = VideoDepthAnything(** model_configs[args.encoder])
    video_depth_anything.load_state_dict(
        torch.load(f'/data/AI_DATA_WX/ykhu/hugging_face/video_depth_anything_{args.encoder}.pth', map_location='cpu'), 
        strict=True
    )
    video_depth_anything = video_depth_anything.to(DEVICE).eval()

    # 处理视频
    try:
        frames, fps = read_video_frames(
            video_path, 
            args.max_len, 
            args.target_fps, 
            args.max_res
        )
        depths = video_depth_anything.infer_video_depth(
            frames, 
            input_size=args.input_size, 
            device=DEVICE, 
            fp32=args.fp32
        )
    except Exception as e:
        print(f"处理视频 {video_path} 时出错: {str(e)}")
        return

    # 保存结果
    video_name = os.path.basename(video_path)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # processed_video_path = os.path.join(output_dir, os.path.splitext(video_name)[0] + '_src.mp4')
    # depth_vis_path = os.path.join(output_dir, os.path.splitext(video_name)[0] + '_vis.mp4')
    # save_video(frames, processed_video_path, fps=fps)
    # save_video(depths, depth_vis_path, fps=fps, is_depths=True, grayscale=args.grayscale)

    # 保存npz格式
    if args.save_npz:
        depth_npz_path = os.path.join(output_dir, os.path.splitext(video_name)[0] + '_depths.npz')
        np.savez_compressed(depth_npz_path, depths=depths)
    
    # 保存exr格式
    if args.save_exr:
        depth_exr_dir = os.path.join(output_dir, os.path.splitext(video_name)[0] + '_depths_exr')
        os.makedirs(depth_exr_dir, exist_ok=True)
        import OpenEXR
        import Imath
        for i, depth in enumerate(depths):
            output_exr = f"{depth_exr_dir}/frame_{i:05d}.exr"
            header = OpenEXR.Header(depth.shape[1], depth.shape[0])
            header["channels"] = {
                "Z": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
            }
            exr_file = OpenEXR.OutputFile(output_exr, header)
            exr_file.writePixels({"Z": depth.tobytes()})
            exr_file.close()
    
    # 保存png格式
    if args.save_png:
        # 为每个视频创建独立的保存目录，避免多进程冲突
        video_base = os.path.splitext(video_name)[0]
        disp_save_dir = os.path.join(args.output_dir, video_base, 'disp')
        image_save_dir = os.path.join(args.output_dir, video_base, 'image')
        
        # 确保目录存在（多进程环境下使用exist_ok=True安全创建）
        os.makedirs(disp_save_dir, exist_ok=True)
        os.makedirs(image_save_dir, exist_ok=True)
        
        # 遍历所有帧并保存
        for idx in range(len(depths)):
            # 处理深度图（归一化到0-255）
            disp = depths[idx]
            d_max, d_min = disp.max(), disp.min()
            # 避免除零错误
            if d_max > d_min:
                disp_norm = (255 * (disp - d_min) / (d_max - d_min)).astype(np.uint8)
            else:
                disp_norm = np.zeros_like(disp, dtype=np.uint8)
            
            # 保存深度图（使用10位数字编号确保顺序）
            disp_path = os.path.join(disp_save_dir, f"{idx:010d}.png")
            cv2.imwrite(disp_path, disp_norm)
            
            # 保存原始帧（转换回BGR格式适应OpenCV）
            frame_bgr = cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR)
            image_path = os.path.join(image_save_dir, f"{idx:010d}.png")
            cv2.imwrite(image_path, frame_bgr)
        
        print(f"视频 {video_name} 的PNG帧已保存至 {os.path.join(args.output_dir, video_base)}")

    print(f"视频 {video_name} 处理完成，使用GPU: {gpu_id}")


def main():
    parser = argparse.ArgumentParser(description='Video Depth Anything (多显卡并行版)')
    # 多显卡配置
    parser.add_argument('--gpus', type=str, default='0', 
                       help='指定使用的GPU编号，用逗号分隔（如0,1,2表示使用第0、1、2张卡）')
    # 输入文件夹
    parser.add_argument('--input_dir', type=str, required=True,
                       help='包含视频文件的输入文件夹路径')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--input_size', type=int, default=518)
    parser.add_argument('--max_res', type=int, default=1280)
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitl'])
    parser.add_argument('--max_len', type=int, default=-1, help='最大视频长度，-1表示无限制')
    parser.add_argument('--target_fps', type=int, default=-1, help='目标FPS，-1表示保持原FPS')
    parser.add_argument('--fp32', action='store_true', help='使用FP32推理（默认FP16）')
    parser.add_argument('--grayscale', action='store_true', help='保存灰度深度图')
    parser.add_argument('--save_npz', action='store_true', help='保存深度图为npz格式')
    parser.add_argument('--save_exr', action='store_true', help='保存深度图为exr格式')
    parser.add_argument('--save_png', action='store_true', help='保存深度图和原始帧为png格式')

    args = parser.parse_args()

    # 解析GPU列表
    gpu_list = [int(gpu.strip()) for gpu in args.gpus.split(',')]
    num_gpus = len(gpu_list)
    if num_gpus == 0:
        raise ValueError("请至少指定一张GPU")

    # 扫描输入文件夹中的所有视频文件
    video_list = []
    if not os.path.isdir(args.input_dir):
        raise ValueError(f"输入路径 {args.input_dir} 不是有效的文件夹")
    
    # 递归扫描文件夹中的所有视频文件
    for root, _, files in os.walk(args.input_dir):
        for file in files:
            file_path = os.path.join(root, file)
            if is_video_file(file_path):
                video_list.append(file_path)

    if not video_list:
        raise ValueError(f"在 {args.input_dir} 中未找到任何视频文件")

    print(f"使用GPU: {gpu_list}，共{num_gpus}张卡")
    print(f"找到视频文件: {len(video_list)} 个，将进行处理")
    for i, video_path in enumerate(video_list):
        print(f"  {i+1}. {video_path}")

    # 分配任务：轮询方式将视频分配给GPU
    tasks = []
    for i, video_path in enumerate(video_list):
        gpu_id = gpu_list[i % num_gpus]  # 轮询分配
        tasks.append((video_path, gpu_id))

    # 使用多进程并行处理
    mp.set_start_method('spawn')  # 确保PyTorch多进程兼容性
    pool = mp.Pool(processes=num_gpus)
    
    # 关键修复：调整partial参数绑定顺序，确保video_path作为第一个位置参数
    # partial函数会将绑定的参数放在前面，所以这里先绑定args，调用时传入video_path和gpu_id
    for video_path, gpu_id in tasks:
        pool.apply_async(
            process_single_video,
            args=(video_path, args, gpu_id),  # 按定义顺序传 video_path, args, gpu_id
            error_callback=lambda e: print(f"处理出错: {e}")
        )

    pool.close()
    pool.join()
    print("所有视频处理完成")
    


if __name__ == '__main__':
    main()
    # os.system('python ./movie_depth_lmdb.py')