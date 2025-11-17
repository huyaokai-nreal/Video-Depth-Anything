import json
import re

def sort_and_group_files(json_data):
    """
    处理JSON数据，将file_name_list按前缀分组（支持任何xxx_0、xxxx_1等格式）并排序，
    每组内先排image再排disp
    """
    file_list = json_data.get('file_name_list', [])
    groups = {}
    
    # 通用正则表达式：
    # 1. 匹配前缀部分（如xxx_0、xxxx_1等）
    # 2. 匹配类型（image或disp）
    # 3. 匹配文件序号
    pattern = r"(.+?_\d+)/(image|disp)/(\d+)"
    print(f"总文件数: {len(file_list)}")
    
    for file in file_list:
        match = re.match(pattern, file)
        if not match:
            print(f"警告: 无法解析文件路径格式 - {file}")
            continue
            
        # 提取分组键和文件信息
        group_key = match.group(1)  # 前缀部分（如xxx_0、xxxx_1）
        file_type = match.group(2)  # 'image' 或 'disp'
        file_num = int(match.group(3))  # 文件序号
        
        # 提取前缀中的基础名称和数字，用于排序
        # 分割最后一个下划线后的数字
        prefix_parts = group_key.rsplit('_', 1)
        if len(prefix_parts) == 2 and prefix_parts[1].isdigit():
            base_prefix = prefix_parts[0]  # 基础前缀（如xxx、xxxx）
            group_num = int(prefix_parts[1])  # 组编号（如0、1）
        else:
            # 处理不符合xxx_0格式的情况，使用整个group_key作为基础前缀
            base_prefix = group_key
            group_num = 0
        
        # 初始化分组
        if group_key not in groups:
            groups[group_key] = {
                'image': [],
                'disp': [],
                'base_prefix': base_prefix,  # 用于组间排序的基础前缀
                'group_num': group_num       # 用于组间排序的数字
            }
        
        # 添加文件到对应分组
        groups[group_key][file_type].append((file, file_num))
    
    # 排序组内文件（先image后disp，每组内按数字排序）
    sorted_groups = {}
    for group_key, content in groups.items():
        # 按文件序号排序
        sorted_images = [item[0] for item in sorted(content['image'], key=lambda x: x[1])]
        sorted_disps = [item[0] for item in sorted(content['disp'], key=lambda x: x[1])]
        sorted_groups[group_key] = {
            'files': sorted_images + sorted_disps,
            'base_prefix': content['base_prefix'],
            'group_num': content['group_num']
        }
    
    # 先按基础前缀排序，再按组编号排序
    sorted_group_items = sorted(
        sorted_groups.items(), 
        key=lambda x: (x[1]['base_prefix'], x[1]['group_num'])
    )
    
    final_groups = {key: item['files'] for key, item in sorted_group_items}
    
    return {
        "lmdb_path": json_data.get("lmdb_path", ""),
        "file_name_list": final_groups
    }

def main():
    out_path = '/data/AI_DATA/byzhou/datasets/mono_depth/seq_test_data/test_landscape.json'
    with open(out_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)
    
    processed_data = sort_and_group_files(json_data)
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=4)
    
    print(f"文件处理完成，结果已保存到 {out_path}")

if __name__ == "__main__":
    main()
