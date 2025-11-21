from typing import List, Any, Dict
import requests
import json
import re
import ast
import cv2
import os
import numpy as np
from io import BytesIO
import base64
from agent_memory.user_info.manager import DBManager as UserInfoManager
from agent_memory.prompt_manager.spatial_entity.manager import DBManager as SpatialEntityManager
from agent_memory.prompt_manager.scene_info.manager import DBManager as SceneInfoManager
from agent_memory.prompt_manager.char_instance_info.manager import DBManager as CharInstanceInfoManager
from screen_to_world_locator import world_position_from_depth, screen_distance_to_world_distance
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union, linemerge
from scipy.signal import find_peaks
from collections import defaultdict, Counter
from dotenv import load_dotenv
load_dotenv()

def _extract_and_parse_json_array(text: str):
    """
    从包含 Markdown 代码块或纯文本的字符串中提取并解析 JSON 数组。
    - 优先提取 ```json ... ``` 或 ``` ... ``` 代码块内的内容
    - 失败则尝试在全文中寻找首个以 [ 开始、] 结束的平衡数组
    - 解析时先 json.loads，失败则进行常见纠错（中英文引号、单引号、尾随逗号）后再尝试
    返回: list 或引发异常
    """
    if not isinstance(text, str) or not text:
        raise ValueError("空响应，无法解析JSON")

    content = text

    # 1) 优先提取 ```json ... ``` 代码块
    m = re.search(r"```json\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
    if not m:
        # 2) 其次提取任意 ``` ... ``` 代码块
        m = re.search(r"```\s*([\s\S]*?)\s*```", content)
    if m:
        candidate = m.group(1)
    else:
        # 3) 无代码块时，尝试在全文中寻找首个平衡的 JSON 数组
        #    从第一个 '[' 开始向后扫描，匹配到成对的 ']' 结束
        start = content.find('[')
        if start == -1:
            raise ValueError("未找到JSON数组起始标记 [ ")
        depth = 0
        end = -1
        for i, ch in enumerate(content[start:], start=start):
            if ch == '[':
                depth += 1
            elif ch == ']':
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            raise ValueError("未找到匹配的 ] 以结束JSON数组")
        candidate = content[start:end+1]

    # 标准化常见问题
    s = candidate.strip()
    # 直接删除中文/智能引号字符，避免被当成 JSON 定界符导致解析错误
    # 保留 ASCII 引号 " 和 ' 不变
    s = s.replace('“', '').replace('”', '').replace('‘', '').replace('’', '')

    def _remove_trailing_commas(x: str) -> str:
        # 移除对象或数组末尾多余逗号: ,}\n 或 ,]\n
        x = re.sub(r",\s*}\s*", "}", x)
        x = re.sub(r",\s*]\s*", "]", x)
        return x

    # 第一轮: 直接尝试严格JSON解析
    try:
        return json.loads(s)
    except Exception:
        pass

    # 第二轮: 移除尾随逗号
    s2 = _remove_trailing_commas(s)
    try:
        return json.loads(s2)
    except Exception:
        pass

    # 第三轮: 将单引号对象转成双引号（避免替换字符串内部合法内容，先粗略处理）
    # 仅当看起来是 Python 风格的 dict/list 时才尝试
    looks_like_py = re.search(r"[\{\[]\s*'", s2) or re.search(r"'\s*:\s*", s2)
    s3 = s2
    if looks_like_py:
        # 简单将键与字符串值的引号替换为双引号
        # 注意：这不是完美方案，但对常见 LLM 输出足够鲁棒
        # 先避免替换数字/布尔/null
        # 采用一个温和的替换：仅替换包围在引号中的成对单引号
        s3 = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\1"', s2)
    try:
        return json.loads(s3)
    except Exception:
        pass

    # 第四轮: 兜底使用 ast.literal_eval 尝试 Python 字面量
    try:
        return ast.literal_eval(s3)
    except Exception as e:
        # 仍失败则抛错并带上片段用于定位问题
        snippet = s3[:500]
        raise ValueError(f"JSON解析失败: {e}. 片段: {snippet}")

class ChatModel():
    def __init__(self, model_name: str, model_provider: str, api_key: str, api_base: str):
        self.model_name = model_name
        self.model_provider = model_provider
        self.api_key = api_key
        self.api_base = api_base
    
    def invoke(self, messages: List[Any], extra_body: Dict[str, Any] = None) -> Any:
        """
        基于ARK API的同步聊天方法，替代原有的chat_model.invoke

        Args:
            messages: 消息列表
            extra_body: 额外参数（可选）

        Returns:
            聊天接口返回的内容
        """
        # 构建请求数据
        payload = {
            "messages": [],
            "model": self.model_name,
            "stream": False
        }

        # 转换消息格式
        for message in messages:
            if isinstance(message, dict):
                # 直接是字典
                if message.get('role', None) and message.get('content', None):
                    payload["messages"].append({
                        "role": message.get('role'),
                        "content": message.get('content')
                    })
                else:
                    payload["messages"].append(message)
            else:
                # 兼容langchain的消息对象
                if hasattr(message, "type") and hasattr(message, "content"):
                    payload["messages"].append({
                        "role": getattr(message, "type"),
                        "content": getattr(message, "content")
                    })

        # 添加额外参数
        if extra_body:
            payload.update(extra_body)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload
            )
            if response.status_code != 200:
                raise Exception(f"ARK API请求失败: {response.status_code} - {response.text}")
            result = response.json()
            # 兼容ARK返回格式
            if "choices" in result and len(result["choices"]) > 0:
                # 返回第一个choice的message内容
                return type("ChatResponse", (), {"content": result["choices"][0]["message"]["content"]})()
            return result
        except Exception as e:
            raise Exception(f"invoke请求异常: {e}")

class EmbeddingModel():
    def __init__(self, model_name: str, api_key: str, api_base: str):
        self.model_name = model_name
        self.api_key = api_key
        self.api_base = api_base

    def embed(self, input_text: str, embed_dim: int = 256) -> List[float]:
        try:
            payload = {
                "input": input_text,
                "model": self.model_name
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            resp = requests.post(f"{self.api_base}/embeddings", headers=headers, json=payload)
            if resp.status_code != 200:
                print(f"嵌入请求失败: {resp.status_code} - {resp.text}")
                return []
            data = resp.json()
            emb = ((data or {}).get("data") or [{}])[0].get("embedding", [])
            
            # 确保是浮点数组
            if isinstance(emb, list):
                try:
                    emb_array = np.array(emb, dtype=float)
                    # numpy normalize
                    emb_normalized = emb_array / np.linalg.norm(emb_array)
                    # 取前1024个元素
                    emb_truncated = emb_normalized[:embed_dim]
                    # 转换为列表
                    return emb_truncated.tolist()
                except Exception:
                    return []
            return []
        except Exception as e:
            print(f"获取文本嵌入异常: {e}")
            return []

def correct_detection_with_vl_single(chat_model, image_base64_str: str) -> Dict:
    """
    使用VL模型修正YOLO检测结果的类别
    
    Args:
        chat_model: 聊天模型实例
        image_base64_str: 图片Base64字符串
        detection_results: YOLO检测结果列表
        
    Returns:
        修正后的检测结果列表
    """
    correction_prompt = f"""
请根据图片中的实际内容，为框选的对象提供最符合画面内容的、合理而详细的对象描述。

## 输出格式
请按照以下JSON格式输出修正结果：
```json
  {{'type': 'type_name', 'desc': '详细的对象描述'}}
```
"""
    
    messages = [{
        "role": "system",
        "content": correction_prompt
    }, {
        "role": "user",
        "content": [
            {
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64_str}"},
                "type": "image_url"
            },
            {
                "text": "以上是我框选的检测结果",
                "type": "text"
            }
        ]
    }]

    # messages = [{
    #     "role": "user",
    #     "content": [
    #         {
    #             "image_url": {"url": image_path},
    #             "type": "image_url"
    #         },
    #         {
    #             "text": "图里有什么",
    #             "type": "text"
    #         }
    #     ]
    # }]
    
    try:
        response = chat_model.invoke(messages, extra_body={"thinking": {"type": "disabled"}})
        print(f"VL模型修正响应: {response.content}")
        
        # 解析JSON响应（更健壮）
        try:
            corrections = _extract_and_parse_json_array(response.content)
            return corrections
        except Exception as pe:
            print(f"VL模型修正JSON解析失败: {pe}")
            return []
    except Exception as e:
        print(f"VL模型修正失败: {e}")
        return []

def _process_triangles_3d_no_layers(triangles_3d):
    """
    内部函数：从 (N, 3, 3) 三角形数组生成单层2D边界（不分层）
    先将所有三角形组成一个三维网格体，然后投影到XY平面形成Polygon
    """
    if len(triangles_3d) == 0:
        return {}
    
    # 计算Z轴范围用于存储
    tri_z_min = triangles_3d[:, :, 2].min(axis=1)
    tri_z_max = triangles_3d[:, :, 2].max(axis=1)
    z_min_global = float(tri_z_min.min())
    z_max_global = float(tri_z_max.max())
    
    # 第一步：将整个3D网格体投影到XY平面
    # 投影操作：(x, y, z) -> (x, y)
    tris_2d = triangles_3d[:, :, [0, 1]]
    
    # # 可视化：将所有2D三角形绘制到PNG图片
    # try:
    #     import matplotlib.pyplot as plt
    #     import matplotlib.patches as patches
        
    #     fig, ax = plt.subplots(figsize=(20, 20))
        
    #     # 计算所有顶点的范围以设置坐标轴
    #     all_points = tris_2d.reshape(-1, 2)
    #     x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
    #     y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()
        
    #     # 绘制所有三角形
    #     valid_count = 0
    #     for i, tri in enumerate(tris_2d):
    #         # 跳过退化的三角形
    #         if (np.linalg.norm(tri[0] - tri[1]) < 1e-6 or
    #             np.linalg.norm(tri[1] - tri[2]) < 1e-6 or
    #             np.linalg.norm(tri[0] - tri[2]) < 1e-6):
    #             continue
            
    #         valid_count += 1
    #         # 创建三角形，只用边界线，不用填充，这样更清晰
    #         triangle = patches.Polygon(tri, closed=True, 
    #                                   edgecolor='black', 
    #                                   facecolor='none', 
    #                                   linewidth=0.3)
    #         ax.add_patch(triangle)
        
    #     # 设置坐标轴范围和等比例
    #     ax.set_xlim(x_min - 1, x_max + 1)
    #     ax.set_ylim(y_min - 1, y_max + 1)
    #     ax.set_aspect('equal')
    #     ax.set_title(f'Projected 2D Triangles - Valid: {valid_count}/{len(tris_2d)}', fontsize=16)
    #     ax.grid(True, alpha=0.3, linestyle='--')
        
    #     # 保存图片
    #     output_path = 'projected_triangles_2d.png'
    #     plt.savefig(output_path, dpi=300, bbox_inches='tight')
    #     print(f"已保存2D投影可视化到: {output_path} (有效三角形: {valid_count}/{len(tris_2d)})")
    #     plt.close()
    # except Exception as e:
    #     print(f"可视化2D投影失败: {e}")
    
    # 第二步：从2D投影构建有效的多边形列表
    polys = []
    for tri in tris_2d:
        # 跳过退化的三角形（边长太短）
        if (np.linalg.norm(tri[0] - tri[1]) < 1e-6 or
            np.linalg.norm(tri[1] - tri[2]) < 1e-6 or
            np.linalg.norm(tri[0] - tri[2]) < 1e-6):
            continue
        
        try:
            p = Polygon(tri)
            # 检查多边形是否有效且面积足够大
            if p.is_valid and not p.is_empty and p.area >= 1e-3:
                polys.append(p)
        except Exception:
            continue
    
    if not polys:
        return {}
    
    # # 可视化所有的polys
    # try:
    #     import matplotlib.pyplot as plt
    #     import matplotlib.patches as mpatches
    #     from matplotlib.patches import Polygon as MatPolygon
        
    #     fig, ax = plt.subplots(figsize=(20, 20))
        
    #     # 绘制所有的polys
    #     for i, poly in enumerate(polys):
    #         coords = list(poly.exterior.coords)
    #         if len(coords) > 0:
    #             mat_poly = MatPolygon(coords, closed=True, 
    #                                  edgecolor='blue', 
    #                                  facecolor='lightblue', 
    #                                  alpha=0.5,
    #                                  linewidth=0.5)
    #             ax.add_patch(mat_poly)
        
    #     # 设置坐标轴范围
    #     all_bounds = [poly.bounds for poly in polys]
    #     if all_bounds:
    #         x_min = min(b[0] for b in all_bounds)
    #         y_min = min(b[1] for b in all_bounds)
    #         x_max = max(b[2] for b in all_bounds)
    #         y_max = max(b[3] for b in all_bounds)
    #         ax.set_xlim(x_min - 1, x_max + 1)
    #         ax.set_ylim(y_min - 1, y_max + 1)
        
    #     ax.set_aspect('equal')
    #     ax.set_title(f'All Polygons (polys) - Count: {len(polys)}', fontsize=16)
    #     ax.grid(True, alpha=0.3, linestyle='--')
        
    #     plt.savefig('all_polys.png', dpi=300, bbox_inches='tight')
    #     print(f"已保存所有polys可视化到: all_polys.png")
    #     plt.close()
    # except Exception as e:
    #     print(f"可视化polys失败: {e}")
    
    # 第三步：将所有三角形组成的网格体合并成单一多边形
    # unary_union 会自动处理重叠、相交等情况
    merged_mesh = unary_union(polys)
    if merged_mesh.is_empty:
        return {}
    
    # # 可视化合并后的merged_mesh - 每个独立的polygon生成一张图
    # try:
    #     import matplotlib.pyplot as plt
    #     import matplotlib.patches as mpatches
    #     from matplotlib.patches import Polygon as MatPolygon
        
    #     # 处理单个或多个多边形
    #     if merged_mesh.geom_type == 'Polygon':
    #         polygons_to_plot = [merged_mesh]
    #     elif merged_mesh.geom_type == 'MultiPolygon':
    #         polygons_to_plot = list(merged_mesh.geoms)
    #     else:
    #         polygons_to_plot = []
        
    #     # 为每个多边形生成单独的图
    #     for idx, poly in enumerate(polygons_to_plot):
    #         fig, ax = plt.subplots(figsize=(20, 20))
            
    #         # 绘制外边界
    #         ext = list(poly.exterior.coords)
    #         if len(ext) > 0:
    #             mat_poly = MatPolygon(ext, closed=True, 
    #                                  edgecolor='red', 
    #                                  facecolor='lightcoral', 
    #                                  alpha=0.5,
    #                                  linewidth=1.0)
    #             ax.add_patch(mat_poly)
            
    #         # 绘制内边界（洞）
    #         for interior in poly.interiors:
    #             ring_coords = list(interior.coords)
    #             if len(ring_coords) > 0:
    #                 mat_poly = MatPolygon(ring_coords, closed=True, 
    #                                      edgecolor='darkred', 
    #                                      facecolor='white', 
    #                                      alpha=0.8,
    #                                      linewidth=0.8)
    #                 ax.add_patch(mat_poly)
            
    #         # 设置坐标轴范围
    #         bounds = poly.bounds
    #         x_min, y_min, x_max, y_max = bounds
    #         ax.set_xlim(x_min - 1, x_max + 1)
    #         ax.set_ylim(y_min - 1, y_max + 1)
            
    #         ax.set_aspect('equal')
    #         ax.set_title(f'Merged Mesh Polygon #{idx} (面积: {poly.area:.2f})', fontsize=16)
    #         ax.grid(True, alpha=0.3, linestyle='--')
            
    #         output_path = f'merged_mesh_polygon_{idx}.png'
    #         plt.savefig(output_path, dpi=300, bbox_inches='tight')
    #         print(f"已保存merged_mesh多边形#{idx}可视化到: {output_path}")
    #         plt.close()
            
    # except Exception as e:
    #     print(f"可视化merged_mesh失败: {e}")
    
    # 处理合并后的结果：可能是单个或多个分离的多边形
    polygon_list = []
    if merged_mesh.geom_type == 'Polygon':
        polygon_list = [merged_mesh]
    elif merged_mesh.geom_type == 'MultiPolygon':
        # 多个分离的多边形，每个都是网格体的独立部分
        polygon_list = list(merged_mesh.geoms)
    else:
        return {}
    
    # 第四步：检测并分割狭窄通道
    # 对每个多边形检查是否有狭窄通道，如果有则分割
    expanded_polygon_list = []
    for polygon in polygon_list:
        split_polygons = _split_narrow_passages(polygon, min_width_threshold=100.0, buffer_distance=10.0)
        expanded_polygon_list.extend(split_polygons)
    
    polygon_list = expanded_polygon_list
    
    # 第五步：为每个多边形创建一层数据
    result = {}
    for idx, polygon in enumerate(polygon_list):
        # 跳过面积太小的多边形
        if polygon.area < 1e-3:
            continue
            
        # 提取外边界
        ext = list(polygon.exterior.coords)
        if len(ext) > 1 and np.allclose(ext[0], ext[-1]):
            ext = ext[:-1]
        exterior = [(float(x), float(y)) for x, y in ext]
        
        # 提取内边界（洞）
        interiors = []
        for ring in polygon.interiors:
            r = list(ring.coords)
            if len(r) > 1 and np.allclose(r[0], r[-1]):
                r = r[:-1]
            interiors.append([(float(x), float(y)) for x, y in r])
        
        # # 可视化每个polygon的内外圈
        # try:
        #     import matplotlib.pyplot as plt
        #     from matplotlib.patches import Polygon as MatPolygon
            
        #     fig, ax = plt.subplots(figsize=(20, 20))
            
        #     # 绘制外边界
        #     if len(exterior) > 0:
        #         mat_poly_ext = MatPolygon(exterior, closed=True, 
        #                                   edgecolor='green', 
        #                                   facecolor='lightgreen', 
        #                                   alpha=0.4,
        #                                   linewidth=2.0,
        #                                   label='Exterior')
        #         ax.add_patch(mat_poly_ext)
            
        #     # 绘制内边界（洞）
        #     for hole_idx, hole in enumerate(interiors):
        #         if len(hole) > 0:
        #             mat_poly_int = MatPolygon(hole, closed=True, 
        #                                      edgecolor='orange', 
        #                                      facecolor='white', 
        #                                      alpha=0.8,
        #                                      linewidth=2.0,
        #                                      label='Interior' if hole_idx == 0 else '')
        #             ax.add_patch(mat_poly_int)
            
        #     # 设置坐标轴范围
        #     bounds = polygon.bounds
        #     x_min, y_min, x_max, y_max = bounds
        #     ax.set_xlim(x_min - 1, x_max + 1)
        #     ax.set_ylim(y_min - 1, y_max + 1)
            
        #     ax.set_aspect('equal')
        #     ax.set_title(f'Polygon List #{idx} - 外圈:{len(exterior)}点, 内圈数:{len(interiors)} (面积: {polygon.area:.2f})', 
        #                 fontsize=16)
        #     ax.grid(True, alpha=0.3, linestyle='--')
        #     if len(interiors) > 0:
        #         ax.legend()
            
        #     output_path = f'polygon_list_{idx}.png'
        #     plt.savefig(output_path, dpi=300, bbox_inches='tight')
        #     print(f"已保存polygon_list#{idx}可视化到: {output_path}")
        #     plt.close()
        # except Exception as e:
        #     print(f"可视化polygon_list失败: {e}")
        
        # 存储这一层的数据
        result[idx] = {
            "z_range": (z_min_global, z_max_global),
            "exterior": exterior,
            "interiors": interiors,
            "vertical_connections": []
        }
    
    return result

def _navmesh_indexed_to_2d_single_layer(vertices, indices):
    """
    输入:
        vertices: list of [x, y, z] (or Nx3 array)
        indices:  list of int, length must be divisible by 3
                e.g., [0,1,2, 1,2,3, ...] → triangles (v0,v1,v2), (v1,v2,v3), ...

    输出:
        单层2D边界（不分层）
    """
    # --- 解析 vertices ---
    verts = np.array(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must be a list of [x, y, z] points (shape Nx3).")

    # --- 解析 indices ---
    idx = np.array(indices, dtype=np.int64)
    if idx.size % 3 != 0:
        raise ValueError("indices length must be divisible by 3.")
    if idx.min() < 0 or idx.max() >= len(verts):
        raise ValueError("indices out of range for vertices.")

    # --- 构建三角形数组 (M, 3, 3) ---
    tri_indices = idx.reshape(-1, 3)  # (M, 3)
    triangles_3d = verts[tri_indices]  # (M, 3, 3)

    return _process_triangles_3d_no_layers(triangles_3d)

max_floor_height = 100000

def _split_narrow_passages(polygon, min_width_threshold=2.0, buffer_distance=0.1):
    """
    检测并分割有狭窄通道的多边形
    
    方法：使用负的buffer来收缩多边形，如果有多层收缩后都能分割，
    说明有狭窄通道，在最窄处分割。
    
    Args:
        polygon: Shapely Polygon对象
        min_width_threshold: 检测狭窄通道的最小宽度阈值
        buffer_distance: 用于收缩检测的缓冲区距离
        
    Returns:
        分割后的多边形列表
    """
    if polygon.area < 1e-3:
        return [polygon]
    
    current_buffer = buffer_distance
    max_iterations = 5
    
    # 尝试不同的buffer距离，找到最合适的收缩
    for iteration in range(max_iterations):
        try:
            shrunk = polygon.buffer(-current_buffer)
        except Exception:
            return [polygon]
        
        if shrunk.is_empty:
            # 收缩得太厉害了，使用上一个成功的分割
            break
            
        # 如果收缩后变成了MultiPolygon，说明找到了狭窄通道
        if shrunk.geom_type == 'MultiPolygon':
            parts = list(shrunk.geoms)
            
            # 只保留两个最大的部分
            if len(parts) >= 2:
                parts = sorted(parts, key=lambda p: p.area, reverse=True)
                result = []
                
                for part in parts[:2]:
                    # 将收缩的部分扩展回来
                    expanded = part.buffer(current_buffer * 2.0)
                    if not expanded.is_empty:
                        # 与原始多边形求交，获取分割后的部分
                        clipped = polygon.intersection(expanded)
                        if clipped.geom_type == 'Polygon' and clipped.area > 1e-3:
                            result.append(clipped)
                        elif clipped.geom_type == 'MultiPolygon':
                            for geom in clipped.geoms:
                                if geom.area > 1e-3:
                                    result.append(geom)
                
                if result and len(result) >= 2:
                    # 验证分割后的部分是否合理
                    total_area = sum(p.area for p in result)
                    if total_area / polygon.area > 0.8:  # 至少保留80%的面积
                        print(f"检测到狭窄通道，分割成 {len(result)} 个部分")
                        return result
        
        # 增加收缩距离，继续尝试
        current_buffer += buffer_distance
    
    return [polygon]

def _navmesh_indexed_to_2d_clustered(vertices, indices):
    """
    输入:
        vertices: list of [x, y, z] (or Nx3 array)
        indices:  list of int, length must be divisible by 3
    
    功能:
        1. 根据Z值范围对三角形进行聚类
        2. 如果三角形的顶点跨多个Z值范围，根据多数顶点决定归属
        3. 对每个聚类分别运行投影、合并、提取边界的流程
    
    输出:
        多层2D边界数据
    """
    # 解析 vertices
    verts = np.array(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must be a list of [x, y, z] points (shape Nx3).")

    # 解析 indices
    idx = np.array(indices, dtype=np.int64)
    if idx.size % 3 != 0:
        raise ValueError("indices length must be divisible by 3.")
    if idx.min() < 0 or idx.max() >= len(verts):
        raise ValueError("indices out of range for vertices.")

    # 构建三角形数组 (M, 3, 3)
    tri_indices = idx.reshape(-1, 3)  # (M, 3)
    triangles_3d = verts[tri_indices]  # (M, 3, 3)
    
    if len(triangles_3d) == 0:
        return {}
    
    # 获取所有顶点的Z值
    all_z = triangles_3d[:, :, 2].flatten()
    z_min_global = float(all_z.min())
    z_max_global = float(all_z.max())
    z_range = z_max_global - z_min_global
    
    if z_range < 0.5:
        # Z值范围太小，不需要聚类，直接处理
        return _process_triangles_3d_no_layers(triangles_3d)
    
    # 使用直方图来找到Z值的峰值
    hist_bin_width = 0.15
    n_bins = max(20, int(z_range / hist_bin_width))
    hist, bin_edges = np.histogram(all_z, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist_norm = hist / hist.max() if hist.max() > 0 else hist
    
    min_floor_height = 1.8
    peak_prominence = 0.15
    min_distance_bins = int(min_floor_height / hist_bin_width)
    
    peaks, _ = find_peaks(
        hist_norm,
        prominence=peak_prominence,
        distance=min_distance_bins
    )
    
    if len(peaks) == 0:
        # 没有找到明显的峰值，直接处理
        return _process_triangles_3d_no_layers(triangles_3d)
    
    # 根据峰值确定Z值范围
    peak_zs = bin_centers[peaks]
    layer_boundaries = []
    for zc in peak_zs:
        half_h = min_floor_height / 2
        layer_boundaries.append((zc - half_h, zc + half_h))
    
    # 对每个三角形进行聚类
    cluster_triangles = {}
    unclassified_tris = []
    
    for tri_idx, tri in enumerate(triangles_3d):
        # 获取三角形的Z值
        tri_z_min = tri[:, 2].min()
        tri_z_max = tri[:, 2].max()
        tri_z_center = tri[:, 2].mean()
        
        # 找到每个顶点所属的层
        vertex_clusters = []
        for z_val in tri[:, 2]:
            for layer_idx, (z_low, z_high) in enumerate(layer_boundaries):
                if z_low <= z_val < z_high:
                    vertex_clusters.append(layer_idx)
                    break
        
        # 如果所有顶点都不在任何层内，或者vertex_clusters为空，找最接近的层
        if not vertex_clusters:
            # 找最接近三角形中心Z值的层
            min_dist = float('inf')
            closest_layer = None
            for layer_idx, (z_low, z_high) in enumerate(layer_boundaries):
                z_mid = (z_low + z_high) / 2
                dist = abs(tri_z_center - z_mid)
                if dist < min_dist:
                    min_dist = dist
                    closest_layer = layer_idx
            
            if closest_layer is not None:
                vertex_clusters = [closest_layer]
            else:
                unclassified_tris.append(tri)
                continue
        
        # 根据多数顶点决定三角形归属
        counter = Counter(vertex_clusters)
        most_common = counter.most_common(1)[0][0]
        
        if most_common not in cluster_triangles:
            cluster_triangles[most_common] = []
        cluster_triangles[most_common].append(tri)
    
    # 处理未被分类的三角形（作为额外的聚类）
    if unclassified_tris:
        print(f"警告: 有 {len(unclassified_tris)} 个三角形未被分类，将归入额外聚类")
        unclassified_idx = len(layer_boundaries)
        cluster_triangles[unclassified_idx] = unclassified_tris
        # 为未分类的三角形创建一个Z范围
        unclassified_z_min = min(tri[:, 2].min() for tri in unclassified_tris)
        unclassified_z_max = max(tri[:, 2].max() for tri in unclassified_tris)
        layer_boundaries.append((unclassified_z_min, unclassified_z_max))
    
    # 验证所有三角形都被分类
    total_classified = sum(len(tris) for tris in cluster_triangles.values())
    if total_classified != len(triangles_3d):
        print(f"警告: 分类不完全 - 总三角形数: {len(triangles_3d)}, 已分类: {total_classified}")
    
    # 重新计算z_range，形成从最底层到最顶层的连续范围
    # 排序所有层的z_low值
    sorted_cluster_indices = sorted(cluster_triangles.keys(), key=lambda idx: layer_boundaries[idx][0])
    
    # 获取全局Z值范围
    global_z_min = min(layer_boundaries[idx][0] for idx in sorted_cluster_indices)
    global_z_max = max(layer_boundaries[idx][1] for idx in sorted_cluster_indices)
    
    print(f"检测到 {len(sorted_cluster_indices)} 个Z值聚类")
    print(f"全局Z值范围: [{global_z_min:.2f}, {global_z_max:.2f}]")
    
    # 对每个聚类分别处理
    all_layers = {}
    global_layer_id = 0
    
    for i, cluster_idx in enumerate(sorted_cluster_indices):
        cluster_tris = np.array(cluster_triangles[cluster_idx])
        cluster_z_low, cluster_z_high = layer_boundaries[cluster_idx]
        
        # 计算分层的z_range
        if i == 0:
            # 最底层：从负最大到第二层的最低值
            z_range_low = global_z_min - max_floor_height  # 使用很大的负值
            if len(sorted_cluster_indices) > 1:
                next_cluster_idx = sorted_cluster_indices[1]
                z_range_high = layer_boundaries[next_cluster_idx][0]
            else:
                z_range_high = global_z_max + max_floor_height
        elif i == len(sorted_cluster_indices) - 1:
            # 最顶层：从该层最低值到正最大
            z_range_low = cluster_z_low
            z_range_high = global_z_max + max_floor_height  # 使用很大的正值
        else:
            # 中间层：从该层最低值到下一层最低值
            next_cluster_idx = sorted_cluster_indices[i + 1]
            next_z_low = layer_boundaries[next_cluster_idx][0]
            z_range_low = cluster_z_low
            z_range_high = next_z_low
        
        print(f"处理聚类 {cluster_idx} (Z范围: [{z_range_low:.2f}, {z_range_high:.2f}]) - {len(cluster_tris)} 个三角形")
        
        # 对该聚类运行处理流程
        cluster_layers = _process_triangles_3d_no_layers(cluster_tris)
        
        # 重新编号并添加到结果中
        for local_layer_id, layer_data in cluster_layers.items():
            all_layers[global_layer_id] = {
                "z_range": (z_range_low, z_range_high),  # 使用分层确定的Z范围
                "exterior": layer_data["exterior"],
                "interiors": layer_data["interiors"],
                "vertical_connections": []
            }
            global_layer_id += 1
    
    print(f"总共生成 {global_layer_id} 个层")
    return all_layers

def caption_with_vl(chat_model, item_name: str, image_url: str) -> List[Dict]:
    """
    使用VL模型生成图片的描述
    """
    caption_prompt = f"""
请仔细查看图片，为图中的物品生成详细且合理的描述。

## 输出格式
请按照以下JSON格式输出物品的详细描述：
```json
{{'desc': '详细的对象描述'}}
```

## 输出要求
1. 为每个物品提供详细的外观描述（颜色、形状、材质等）
"""
    
    messages = [{
        "role": "system",
        "content": caption_prompt
    }, {
        "role": "user",
        "content": [
            {
                "image_url": {"url": image_url},
                "type": "image_url"
            },
            {
                "text": f"请为图片中的物品:{item_name}生成详细且合理的描述",
                "type": "text"
            }
        ]
    }]
    
    try:
        response = chat_model.invoke(messages, extra_body={"thinking": {"type": "disabled"}})
        print(f"VL模型修正响应: {response.content}")
        
        # 解析JSON响应（更健壮）
        try:
            corrections = _extract_and_parse_json_array(response.content)
            return corrections
        except Exception as pe:
            print(f"VL模型修正JSON解析失败: {pe}")
            return []
    except Exception as e:
        print(f"VL模型修正失败: {e}")
        return []

def caption_region(chat_model, entities_desc_in_region: List[str]) -> List[Dict]:
    """
    使用VL模型生成区域内的物品描述
    """
    caption_prompt = """
根据region内的物品描述，为region取一个合理的有代表性的名称，并生成一个详细的描述。
区域内的物品描述如下：
{entities_desc_in_region}
## 输出格式
请按照以下JSON格式输出区域描述：
```json
{{'name': '区域名称', 'desc': '详细的对象描述'}}
```
""".format(entities_desc_in_region=entities_desc_in_region)
    
    messages = [{
        "role": "system",
        "content": caption_prompt
    }]
    
    try:
        response = chat_model.invoke(messages, extra_body={"thinking": {"type": "disabled"}})
        print(f"VL模型修正响应: {response.content}")
        
        # 解析JSON响应（更健壮）
        try:
            corrections = _extract_and_parse_json_array(response.content)
            return corrections
        except Exception as pe:
            print(f"VL模型修正JSON解析失败: {pe}")
            return []
    except Exception as e:
        print(f"VL模型修正失败: {e}")
        return []

def scene_bake_entities(scene_name:str):
    chat_model = ChatModel(
        model_name=os.environ.get("VLM_MODEL_NAME", "doubao-seed-1-6-vision-250815"),
        api_key=os.environ.get("VLM_API_KEY", "dc7e10e7-1095-40ae-a172-3a7d16fc1e61"),
        api_base=os.environ.get("VLM_API_BASE", "https://ark.cn-beijing.volces.com/api/v3"),
        model_provider="openai"
    )
    embedding_model = EmbeddingModel(
        model_name=os.environ.get("EMB_MODEL_NAME", "doubao-embedding-large-text-250515"),
        api_key=os.environ.get("VLM_API_KEY", "dc7e10e7-1095-40ae-a172-3a7d16fc1e61"),
        api_base=os.environ.get("VLM_API_BASE", "https://ark.cn-beijing.volces.com/api/v3"),
    )

    scene_bake_data = os.environ.get("SCENE_BAKE_DATA", None)
    data_is_local = False
    if scene_bake_data:
        scene_info_url = f"{scene_bake_data}{scene_name}/scene.json"
        data_is_local = True
    else:
        scene_info_url = f"https://aura-view-eye.tos-cn-beijing.volces.com/scene_assets/{scene_name}/scene.json"
    # 直接下载为内存数据（不落地临时文件）
    if data_is_local == False:
        try:
            print(f"正在下载 scene_info.json: {scene_info_url}")
            resp_scene_info = requests.get(scene_info_url, timeout=30)
            resp_scene_info.raise_for_status()
            scene_info_data = json.loads(resp_scene_info.content.decode('utf-8'))
            print("scene_info.json 下载并解析完成")
        except Exception as e:
            raise Exception(f"下载资源失败: {e}")
    else:
        try:
            print("正在读取 local file")
            scene_info_data = json.load(open(scene_info_url, 'r'))
        except Exception as e:
            raise Exception(f"下载资源失败: {e}")
    
    scene_name = scene_info_data['sceneName']
    scene_info = SceneInfoManager().get_scene_info_by_scene_name(scene_name)
    scene_id = scene_info.scene_id
    # spatial_db_manager = SpatialEntityManager()
    # assets_dict = {}
    # for asset in scene_info_data['assets']['meshAssets']:
    #     assets_dict[asset['assetUniqueName']] = {'imageFileName': asset['imageFileName'], 'boundingBox_origin': asset['boundingBox']['origin'], 'boundingBox_extent': asset['boundingBox']['extent']}
    # for entity in scene_info_data['actorList']:
    #     boundingBox_origin = np.array(assets_dict[entity['usedAssetNames'][0]]['boundingBox_origin'])
    #     boundingBox_extent = np.array(assets_dict[entity['usedAssetNames'][0]]['boundingBox_extent'])
    #     world_pos = np.array(entity['worldTransform']['translation'])
    #     # 中心点 = 最小坐标 + 尺寸的一半
    #     bbox_center = (boundingBox_origin + world_pos) + boundingBox_extent / 2
    #     boundingBox = np.concatenate([bbox_center, boundingBox_extent])
    #     print(f"实体 {entity['usedAssetNames'][0]} 的边界框中心点: {bbox_center}")
    #     entity_id, is_new_item = spatial_db_manager.add_entity(
    #         session_id="static",
    #         scene_id=scene_id,
    #         entity_type='object',
    #         entity_class=entity['usedAssetNames'][0],
    #         world_pos=bbox_center,  # 使用计算出的边界框中心点
    #         world_bb=boundingBox,
    #         confidence=1.0,
    #         parent_id=None,
    #         max_age_sec=100000000.0,
    #     )
    #     if is_new_item:
    #         if 'description' not in assets_dict[entity['usedAssetNames'][0]]:
    #             file_name = assets_dict[entity['usedAssetNames'][0]]['imageFileName']
    #             image_url = f"https://aura-view-eye.tos-cn-beijing.volces.com/scene_assets/{scene_name}/assets/{file_name}"
    #             description = caption_with_vl(chat_model, entity['usedAssetNames'][0], image_url)
    #             desc_vector = embedding_model.embed(description['desc'])
    #             assets_dict[entity['usedAssetNames'][0]]['description'] = description['desc']
    #             assets_dict[entity['usedAssetNames'][0]]['description_vector'] = desc_vector
    #         spatial_db_manager.update_item_description(
    #             session_id="static",
    #             scene_id=scene_id,
    #             entity_id=entity_id,
    #             description=assets_dict[entity['usedAssetNames'][0]]['description'],
    #             description_vector=assets_dict[entity['usedAssetNames'][0]]['description_vector'],
    #         )
    triangles = scene_info_data['assets']['navmesh']['triangles']
    for cluster in scene_info_data['assets']['navmesh']['areas']:
        indices = cluster['indices']
        if len(indices) == 0:
            continue
        layers = _navmesh_indexed_to_2d_clustered(triangles, indices)
        for layer_id, layer in layers.items():
            entity_id, is_new_item = SpatialEntityManager().get_instance().add_region(
                session_id="static",
                scene_id=scene_id,
                entity_class=f"navmesh_{layer_id}",
                outer_points=layer["exterior"],
                inner_points=layer["interiors"],
                z_range=layer["z_range"],
                confidence=1.0,
                parent_id=None
            )


# if __name__ == "__main__":
    # chat_model = ChatModel(
    #     model_name=os.environ.get("VLM_MODEL_NAME", "doubao-seed-1-6-vision-250815"),
    #     api_key=os.environ.get("VLM_API_KEY", "dc7e10e7-1095-40ae-a172-3a7d16fc1e61"),
    #     api_base=os.environ.get("VLM_API_BASE", "https://ark.cn-beijing.volces.com/api/v3"),
    #     model_provider="openai"
    # )
    # embedding_model = EmbeddingModel(
    #     model_name=os.environ.get("EMB_MODEL_NAME", "doubao-embedding-large-text-250515"),
    #     api_key=os.environ.get("VLM_API_KEY", "dc7e10e7-1095-40ae-a172-3a7d16fc1e61"),
    #     api_base=os.environ.get("VLM_API_BASE", "https://ark.cn-beijing.volces.com/api/v3"),
    # )
    #get all regions
    # regions = SpatialEntityManager().get_instance().query_items_by_type("894a42a7-a517-4479-8233-75b0642d1aa6", "region", max_age_sec=100000000.0, limit=1000)
    # for region in regions:
    #     entities = SpatialEntityManager().get_instance().query_items_in_region(
    #         scene_id="894a42a7-a517-4479-8233-75b0642d1aa6",
    #         region_entity_id=region['entity_id'],
    #         max_age_sec=100000000.0,
    #         limit=1000
    #     )
    #     if len(entities) == 0:
    #         continue
    #     entity_desc_in_region = []
    #     for entity in entities:
    #         entity_desc_in_region.append(entity['description'])
    #     entity_desc_in_region = list(set(entity_desc_in_region))
    #     entity_desc_in_region = ' '.join(entity_desc_in_region)
    #     region_info = caption_region(chat_model, entity_desc_in_region)
    #     print(region_info)
    #     region_info_vector = embedding_model.embed(region_info['desc'])
    #     SpatialEntityManager().get_instance().update_item_description(
    #         session_id="static",
    #         scene_id="894a42a7-a517-4479-8233-75b0642d1aa6",
    #         entity_id=region['entity_id'],
    #         description=region_info['desc'],
    #         description_vector=region_info_vector,
    #         item_name=region_info['name']
    #     )
    # entity_classes = SpatialEntityManager().get_instance().get_all_entity_classes(scene_id="894a42a7-a517-4479-8233-75b0642d1aa6", session_id="static")
    # print(entity_classes)
    # for entity_class in entity_classes:
    #     entities = SpatialEntityManager().get_instance().query_items_by_class(scene_id="894a42a7-a517-4479-8233-75b0642d1aa6", entity_class=entity_class, session_id="static")
    #     if len(entities) == 0:
    #         continue
    #     if len(entities[0]['description']) == 0:
    #         continue
    #     # 检查是否已有 description_vector_1024，如果有则跳过
    #     desc_vec_1024 = entities[0].get('description_vector_1024')
    #     skip = False if desc_vec_1024 is None else len(desc_vec_1024) > 0
    #     if skip:
    #         continue
    #     description_vector_1024 = embedding_model.embed(entities[0]['description'], embed_dim=1024)
    #     for entity in entities:
    #         if len(description_vector_1024) == 0:
    #             continue
    #         SpatialEntityManager().get_instance().update_item_description_1024(
    #             session_id="static",
    #             scene_id="894a42a7-a517-4479-8233-75b0642d1aa6",
    #             entity_id=entity['entity_id'],
    #             description_vector_1024=description_vector_1024,
    #         )
    # todo calculate region for each entity
    # entity_classes = SpatialEntityManager().get_instance().get_all_entity_classes(scene_id="894a42a7-a517-4479-8233-75b0642d1aa6", session_id="static")
    # for entity_class in entity_classes:
    #     entities = SpatialEntityManager().get_instance().query_items_by_class(scene_id="894a42a7-a517-4479-8233-75b0642d1aa6", entity_class=entity_class, session_id="static")
    #     if len(entities) == 0:
    #         continue


    #     description_vector_1024 = embedding_model.embed(entities[0]['description'], embed_dim=1024)
    #     for entity in entities:
    #         SpatialEntityManager().get_instance().update_item_description_1024(
    #             session_id="static",
    #             scene_id="894a42a7-a517-4479-8233-75b0642d1aa6",