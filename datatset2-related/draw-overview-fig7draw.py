import copy
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
from matplotlib.ticker import MaxNLocator

# 归一化 task 以匹配 colormap

X, Y, Z, C = [], [], [], []
T = 20
N = 7
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# 初始化一个三维数组来存储满足条件的体素信息
# min_task = 1969
min_task = 1
max_task = 22
max_loss_rsecurity_T = 35
max_loss_csecurity_T = 660

min_loss_rsecurity_T = 1
min_loss_csecurity_T = 1

step_rsecurity = 2
step_csecurity = 30
step_Task = 1
K = 30  # 你需要的颜色数量
colormap = cm.viridis  # 选择 colormap
norm = plt.Normalize(vmin=0, vmax=K - 1)
colors_list = [colormap(norm(i)) for i in range(K)]
voxels = np.zeros((
    (max_loss_rsecurity_T - min_loss_rsecurity_T) // step_rsecurity + 1,
    (max_loss_csecurity_T - min_loss_csecurity_T) // step_csecurity + 1,
    (max_task - min_task) // step_Task + 1
), dtype=bool)
colors = np.empty(voxels.shape, dtype=object)

json_filename = "voxel_data.json"

with open(json_filename, "r") as json_file:
    loaded_data = json.load(json_file)

# 重新构造体素数据
voxels_loaded = np.zeros_like(voxels, dtype=bool)
colors_loaded = np.empty_like(colors, dtype=object)

for idx, (voxel_idx, color, coord) in enumerate(
        zip(loaded_data["voxels"], loaded_data["colors"], loaded_data["coordinates"])):
    x_idx, y_idx, z_idx = voxel_idx
    voxels_loaded[x_idx, y_idx, z_idx] = True
    colors_loaded[x_idx, y_idx, z_idx] = tuple(color)  # 颜色格式转换
# 绘制体素图
ax.voxels(voxels_loaded, facecolors=colors_loaded, edgecolor=(0, 0, 0, 0.5))

# 计算缩放后的刻度值
xticks = np.linspace(0, voxels.shape[0] - 1, 6, dtype=int)
yticks = np.linspace(0, voxels.shape[1] - 1, 6, dtype=int)
zticks = np.linspace(0, voxels.shape[2] - 1, 6, dtype=int)

# 计算刻度对应的实际数值
xtick_labels = [f"{(step_rsecurity * x + min_loss_rsecurity_T) / 100:.2f}" for x in xticks]
ytick_labels = [f"{(y * step_csecurity + min_loss_csecurity_T) / 100:.2f}" for y in yticks]
ztick_labels = [f"{z * step_Task + min_task}" for z in zticks]

ax.set_xticks(xticks)
ax.set_xticklabels(xtick_labels)

ax.set_yticks(yticks)
ax.set_yticklabels(ytick_labels)

ax.set_zticks(zticks)
ax.set_zticklabels(ztick_labels)
ax.invert_xaxis()
ax.invert_yaxis()
ax.set_xlabel(r'$\mathrm{S_{r}}$', fontsize=14)
ax.set_ylabel(r'$\mathrm{S_{c}}$', fontsize=14)
ax.set_zlabel('Capacity(KB)', fontsize=14)
ax.set_title('3D Voxel Visualization of Satisfied Conditions')
plt.savefig("voxel_plot111.pdf", format="pdf", dpi=1300)
plt.show()

from collections import defaultdict

# 参数
step_Task = 1
min_task = 1
step_rsecurity = 2
step_csecurity = 30
min_loss_rsecurity_T = 1
min_loss_csecurity_T = 1

# 聚合最大z索引
sr_sc_to_max_z = defaultdict(int)

for voxel in loaded_data["voxels"]:
    x_idx, y_idx, z_idx = voxel
    key = (x_idx, y_idx)
    sr_sc_to_max_z[key] = max(sr_sc_to_max_z[key], z_idx)

# 输出每组(S_r, S_c)对应的最大capacity值（单位 KB）
for (x_idx, y_idx), max_z in sorted(sr_sc_to_max_z.items()):
    sr = (x_idx * step_rsecurity + min_loss_rsecurity_T) / 100
    sc = (y_idx * step_csecurity + min_loss_csecurity_T) / 100
    capacity = max_z * step_Task + min_task
    print(f"{x_idx},{y_idx}--S_r={sr:.2f}, S_c={sc:.2f} => Max Capacity: {capacity} KB")

from collections import defaultdict

# 保存每组 (x, y) 的已知 z 值
xy_to_zset = defaultdict(set)

# 收集已知体素点
for voxel_idx in loaded_data["voxels"]:
    x, y, z = voxel_idx
    xy_to_zset[(x, y)].add(z)

# 查找缺失但应存在的体素 z 值
for (x, y), z_set in xy_to_zset.items():
    max_z = max(z_set)
    expected_zs = set(range(0, max_z + 1))
    missing_zs = sorted(expected_zs - z_set)

    if missing_zs:
        sr_val = (min_loss_rsecurity_T + x * step_rsecurity) / 100
        sc_val = (min_loss_csecurity_T + y * step_csecurity) / 100
        print(f"[S_r={sr_val:.2f}, S_c={sc_val:.2f}] => Max Capacity: {min_task + max_z * step_Task} KB")
        for z in missing_zs:
            cap_val = min_task + z * step_Task
            print(f"    - Missing voxel (should exist): Capacity={cap_val} KB (z={z})")
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from mpl_toolkits.mplot3d import Axes3D

points = []
values = []

for (x_idx, y_idx), max_z in sorted(sr_sc_to_max_z.items()):
    sr = (x_idx * step_rsecurity + min_loss_rsecurity_T) / 100
    sc = (y_idx * step_csecurity + min_loss_csecurity_T) / 100
    capacity = max_z * step_Task + min_task
    points.append((sr, sc))
    values.append(capacity)

points = np.array(points)
values = np.array(values)

sr_lin = np.linspace(points[:, 0].min(), points[:, 0].max(), 100)
sc_lin = np.linspace(points[:, 1].min(), points[:, 1].max(), 100)
sr_grid, sc_grid = np.meshgrid(sr_lin, sc_lin)

# 使用 griddata 插值获得每个网格点的容量
capacity_grid = griddata(points, values, (sr_grid, sc_grid), method='cubic')

# 绘图
fig = plt.figure(figsize=(14, 7))
ax = fig.add_subplot(111, projection='3d')
ax.invert_xaxis()
ax.set_box_aspect((1.5, 1.5, 0.65))
surf = ax.plot_surface(sr_grid, sc_grid, capacity_grid, cmap='plasma', edgecolor='none', alpha=0.9)
ax.contour(sr_grid, sc_grid, capacity_grid, zdir='z', offset=capacity_grid.min(), cmap='Greys', linewidths=1)
ax.set_xlabel(r'Per-slot Leakage $\mathrm{L_{slot}}$', fontsize=14)
ax.set_ylabel(r'Per-channel Leakage $\mathrm{L_{channel}}$', fontsize=14)
ax.set_zlabel('Capacity(KB)', fontsize=14)

fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5,pad=0.07)
plt.savefig("voxel_plot111.pdf", format="pdf", dpi=1300)
plt.show()

capacity_to_coords = defaultdict(list)
for (x_idx, y_idx), max_z in sorted(sr_sc_to_max_z.items()):
    sr = (x_idx * step_rsecurity + min_loss_rsecurity_T) / 100
    sc = (y_idx * step_csecurity + min_loss_csecurity_T) / 100
    capacity = max_z * step_Task + min_task
    capacity_to_coords[capacity].append((sr, sc))
from simple import find_optimal_Q

result = {}
for capacity in sorted(capacity_to_coords):
    coords_list = capacity_to_coords[capacity]
    # 选择使 sr+sc 最小的点
    best_sr, best_sc = min(coords_list, key=lambda x: x[0] + x[1])
    print(best_sr, best_sc, capacity)
    optimal_Q = find_optimal_Q(best_sr * 100, best_sc * 100, capacity)
    while optimal_Q is None:
        best_sr += 0.01
        best_sc += 0.01
        optimal_Q = find_optimal_Q(best_sr * 100, best_sc * 100, capacity)
    print('real', best_sr, best_sc, capacity)
    col_means = optimal_Q.mean(axis=0)
    result[str(capacity)] = [round(float(v), 4) for v in col_means]

with open('capacity_to_q.json', 'w') as f:
    json.dump(result, f, indent=2)
