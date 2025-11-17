import os,cv2,json,re

def sort_json_file(json_path):
    """
    读取JSON文件并对其中的file_name_list进行排序，直接覆盖原文件
    
    参数:
        json_path (str): 输入/输出JSON文件的路径
    """
    # 读取JSON文件
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 获取file_name_list
    file_list = data.get('file_name_list', [])
    
    # 分离image和disp文件
    image_files = [f for f in file_list if f.startswith('image/')]
    disp_files = [f for f in file_list if f.startswith('disp/')]
    
    # 定义排序函数，提取文件名中的数字部分
    def extract_number(filename):
        match = re.search(r'\d+', filename)
        return int(match.group()) if match else 0
    
    # 分别对image和disp文件进行排序
    sorted_image_files = sorted(image_files, key=extract_number)
    sorted_disp_files = sorted(disp_files, key=extract_number)
    
    # 合并排序后的列表
    sorted_file_list = sorted_image_files + sorted_disp_files
    
    # 更新JSON数据
    data['file_name_list'] = sorted_file_list
    
    # 覆盖写入原文件
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    
    with open(os.path.join(json_path), 'r')  as f:
        annos = json.load(f)

    lmdb_path = annos["lmdb_path"]
    file_name_list = annos["file_name_list"]
    save_file_list = []
    save_file_dict = {}
    cam_in = [100.0, 100.0, 100.0, 100.0]

    for file_name in file_name_list:
        if "disp/" in file_name:
            continue
        curr_file = [{'rgb':file_name+'.jpg', 'depth':file_name.replace("image/", "disp/")+'.jpg', 'cam_in':cam_in}]
        save_file_list = save_file_list + curr_file

    save_file_dict["files"] = save_file_list
    save_file_dict["lmdb_path"] = lmdb_path
    save_file_dict.pop("file_name_list", None)
    with open(json_path, 'w') as fj:
        json.dump(save_file_dict, fj)
    print(f"已排序JSON文件: {json_path}")
    
root_path = '/data/AI_DATA/byzhou/datasets/mono_depth/depth_raw_seq_data'
for movie in sorted(os.listdir(root_path)):
    # import ipdb;ipdb.set_trace()
    # if os.path.exists(os.path.join('/data/AI_DATA/byzhou/datasets/mono_depth/seq_train_data', f'{movie}.json')):
    #     continue
    if 'movie' not in movie:
        continue
    num = int(movie.split('_')[-1])
    if num in [0, 20,40,60,80,100]:  # 这些是在seq_test_data，不必再生成
        continue
    # if num <= 262:
    #     continue
    
    out_path = os.path.join(root_path,movie)
    json_dir = '/data/AI_DATA/byzhou/datasets/mono_depth/seq_train_data'
    if os.path.exists(os.path.join(json_dir, movie+'.json')):
        continue
    # print(movie)
    lmdb_run_cmd = f" python image_to_lmdb.py {out_path}  -m -o /data/AI_DATA/byzhou/datasets/mono_depth/seq_lmdb_data/ -on {movie} --json_dir {json_dir}"
    os.system(lmdb_run_cmd)
    meta_json_path = os.path.join(json_dir, f'{movie}.json')
    sort_json_file(meta_json_path)