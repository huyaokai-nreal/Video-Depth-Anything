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
import os, cv2
import torch

from video_depth_anything.video_depth import VideoDepthAnything
from utils.dc_utils import read_video_frames, save_video

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Video Depth Anything')
    parser.add_argument('--input_video', type=str, default='./assets/example_videos/davis_rollercoaster.mp4')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--input_size', type=int, default=518)
    parser.add_argument('--max_res', type=int, default=1280)
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitl'])
    parser.add_argument('--max_len', type=int, default=-1, help='maximum length of the input video, -1 means no limit')
    parser.add_argument('--target_fps', type=int, default=-1, help='target fps of the input video, -1 means the original fps')
    parser.add_argument('--fp32', action='store_true', help='model infer with torch.float32, default is torch.float16')
    parser.add_argument('--grayscale', action='store_true', help='do not apply colorful palette')
    parser.add_argument('--save_npz', action='store_true', help='save depths as npz')
    parser.add_argument('--save_png', action='store_true', help='save depths as png')
    parser.add_argument('--save_exr', action='store_true', help='save depths as exr')

    args = parser.parse_args()

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    }
    video_depth_anything = VideoDepthAnything(**model_configs[args.encoder])
    video_depth_anything.load_state_dict(torch.load(f'./checkpoints/video_depth_anything_{args.encoder}.pth', map_location='cpu'), strict=True)
    for input_video in os.listdir(args.input_video):
        print(input_video)
        if input_video in ['people.mp4', 'SV_20250707_164736.mp4', 'SV_20250707_164554.mp4']:
            continue
        input_video = os.path.join(args.input_video, input_video)
        print(input_video)
        video_depth_anything = video_depth_anything.to(DEVICE).eval()
        frames, target_fps = read_video_frames(input_video, args.max_len, args.target_fps, args.max_res)
        depths = video_depth_anything.infer_video_depth(frames, input_size=args.input_size, device=DEVICE, fp32=args.fp32)
        # import ipdb;ipdb.set_trace()
        video_name = os.path.basename(input_video)
        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir)

        # processed_video_path = os.path.join(args.output_dir, os.path.splitext(video_name)[0]+'_src.mp4')
        # depth_vis_path = os.path.join(args.output_dir, os.path.splitext(video_name)[0]+'_vis.mp4')
        # save_video(frames, processed_video_path, fps=target_fps)
        # save_video(depths, depth_vis_path, fps=target_fps, is_depths=True, grayscale=args.grayscale)

        if args.save_png:
            disp_save_dir = os.path.join(args.output_dir, os.path.splitext(video_name)[0], 'disp')
            image_save_dir = os.path.join(args.output_dir, os.path.splitext(video_name)[0], 'image')
            os.makedirs(disp_save_dir, exist_ok=True)
            os.makedirs(image_save_dir, exist_ok=True)
            print(len(depths))
            for idx in range(len(depths)):
                disp = depths[idx]
                d_max,d_min = disp.max(),disp.min()
                disp_norm = (255 * (disp - d_min) / (d_max - d_min)).astype(np.uint8)
                cv2.imwrite(os.path.join(disp_save_dir, f"{idx:010d}.png"), disp_norm)
                cv2.imwrite(os.path.join(image_save_dir, f"{idx:010d}.png"), 
                            cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR))
            print(f"save res in {os.path.join(args.output_dir, os.path.splitext(video_name)[0])}")
            
            
        if args.save_npz:
            depth_npz_path = os.path.join(args.output_dir, os.path.splitext(video_name)[0]+'_depths.npz')
            np.savez_compressed(depth_npz_path, depths=depths)
        if args.save_exr:
            depth_exr_dir = os.path.join(args.output_dir, os.path.splitext(video_name)[0]+'_depths_exr')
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

    


