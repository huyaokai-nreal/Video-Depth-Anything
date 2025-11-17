import os
import shutil
from concurrent.futures import ThreadPoolExecutor

root_path = '/data/AI_DATA/byzhou/datasets/mono_depth/depth_raw_seq_data'

def copy_movie(movie):
    """处理单个文件夹的复制任务"""
    # 提取数字编号
    try:
        num = int(movie.split('_')[-1])
    except (IndexError, ValueError):
        print(f"跳过无效文件夹: {movie}")
        return
    
    # 跳过不需要处理的文件夹
    if num in [0, 20, 40, 60, 80, 100]:
        return
    
    # 确定目标保存目录
    if 1000 < num <= 1522:
        save_dir = os.path.join(root_path, "movie1000_1521")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 检查是否已存在，避免重复复制
    dest_path = os.path.join(save_dir, movie)
    if os.path.exists(dest_path):
        print(f"已存在，跳过: {movie}")
        return
    
    # 执行复制
    try:
        src_path = os.path.join(root_path, movie)
        print(f'复制中: {movie}')
        # 使用shutil.copytree替代os.system，更高效且跨平台
        shutil.copytree(src_path, dest_path)
        print(f'完成: {movie}')
    except Exception as e:
        print(f'复制失败 {movie}: {str(e)}')

def main():
    # 获取所有包含'movie'的文件夹
    movies = [
        movie for movie in sorted(os.listdir(root_path))
        if 'movie' in movie and os.path.isdir(os.path.join(root_path, movie))
    ]
    
    print(f"发现 {len(movies)} 个需要处理的文件夹")
    
    # 使用线程池并行处理，线程数可根据CPU核心数调整
    # 通常设置为CPU核心数*2较为合适
    max_workers = min(10, len(movies))  # 限制最大线程数为10，避免资源耗尽
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        executor.map(copy_movie, movies)
    
    print("所有复制任务处理完毕")

if __name__ == "__main__":
    main()
