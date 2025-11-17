import os
from concurrent.futures import ProcessPoolExecutor

root_path = '/data/AI_DATA/byzhou/datasets/mono_depth/depth_raw_seq_data/vertical'

def count_png_in_image_dir(movie_dir):
    """统计一个 movie 目录中 image 文件夹里的 PNG 数量"""
    disp_dir = os.path.join(movie_dir, 'image')
    if not os.path.isdir(disp_dir):
        return os.path.basename(movie_dir), 0
    count = sum(1 for f in os.scandir(disp_dir)
                if f.is_file() and f.name.lower().endswith('.png'))
    return os.path.basename(movie_dir), count

if __name__ == "__main__":
    movie_dirs = [
        os.path.join(root_path, d)
        for d in os.listdir(root_path)
        if d.startswith('movie') and os.path.isdir(os.path.join(root_path, d))
    ]

    total_count = 0
    with ProcessPoolExecutor() as executor:
        for movie_name, count in executor.map(count_png_in_image_dir, movie_dirs):
            print(movie_name, count)
            total_count += count

    print('sum:', total_count)
