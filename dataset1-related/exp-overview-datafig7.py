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
from collections import defaultdict

# 归一化 task 以匹配 colormap
q_record_by_capacity = defaultdict(list)
# 归一化 task 以匹配 colormap

X, Y, Z, C = [], [], [], []
T = 20
N = 7
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# 初始化一个三维数组来存储满足条件的体素信息
# min_task = 1969
min_task = 1
max_task = 176
max_loss_rsecurity_T = 12
max_loss_csecurity_T = 210
SCALEMAXTASK = 1
min_loss_rsecurity_T = 1
min_loss_csecurity_T = 1

step_rsecurity = 1  # 可自定义
step_csecurity = 10
step_Task = 5
K = 30  # 你需要的颜色数量
yellow = (1.0, 0.9, 0.2, 1.0)  # RGBA 纯黄色，最后一个是透明度
colors_list = [yellow for _ in range(K)]
voxels = np.zeros((
    (max_loss_rsecurity_T - min_loss_rsecurity_T) // step_rsecurity + 1,
    (max_loss_csecurity_T - min_loss_csecurity_T) // step_csecurity + 1,
    (max_task - min_task) // step_Task + 1
), dtype=bool)
colors = np.empty(voxels.shape, dtype=object)

for task in range(min_task, max_task, step_Task):
    CRS = np.array([
        [106 * 0.00732 / SCALEMAXTASK, 0.96, 0.037],
        [147 * 0.00732 / SCALEMAXTASK, 0.96, 0.032],
        [193 * 0.00732 / SCALEMAXTASK, 0.95, 0.031],
        [246 * 0.00732 / SCALEMAXTASK, 0.96, 0.03],
        [98.44 * 0.00732 / SCALEMAXTASK, 0.9602, 0.031],
        [300.53 * 0.00732 / SCALEMAXTASK, 0.86, 0.1],
        [190.13 * 0.00732 / SCALEMAXTASK, 0.8804, 0.1041],
    ], dtype=np.float32)
    CRS = torch.from_numpy(CRS).to(torch.float32)
    for loss_rsecurity_T in range(min_loss_rsecurity_T, max_loss_rsecurity_T, step_rsecurity):
        for loss_csecurity_T in range(min_loss_csecurity_T, max_loss_csecurity_T, step_csecurity):
            have_satisfied = False
            x = loss_rsecurity_T / 100
            y = loss_csecurity_T / 100
            z = task
            for i in range(30):
                if have_satisfied:
                    break
                _ = torch.rand(T, N) * 0.1
                assert (_ >= 0).all()
                Q = nn.Parameter(copy.deepcopy(_))


                def calc_usage():
                    _c = CRS[:, 0] * CRS[:, 1]
                    _cr = torch.matmul(_c.unsqueeze(0), Q.T).sum()
                    _s = torch.mul(Q, CRS[:, 2])

                    max_values, _ = torch.max(_s, dim=1)
                    _row_s = torch.max(max_values)
                    column_sums = torch.sum(_s, dim=0)
                    _col_s = torch.max(column_sums)
                    # loss_capacity = torch.relu(1 - _cr)
                    loss_capacity = torch.relu(task / SCALEMAXTASK - _cr)
                    loss_rsecurity = torch.relu(_row_s - loss_rsecurity_T / 100)
                    loss_csecurity = torch.relu(_col_s - loss_csecurity_T / 100)
                    return loss_capacity, loss_rsecurity, loss_csecurity


                optimizer = optim.Adam([Q], lr=0.05)
                _loss_step = []


                def _f(a):
                    return float(a.detach().numpy())


                for _step in range(100):
                    optimizer.zero_grad()
                    loss_capacity, loss_rsecurity, loss_csecurity = calc_usage()
                    loss = loss_csecurity + loss_capacity + loss_rsecurity
                    loss.backward()
                    optimizer.step()

                    Q.data = torch.clamp(Q.data, min=0, max=1)
                    _loss_step.append(_f(loss))


                def target(QQQ):
                    _c = CRS[:, 0] * CRS[:, 1]
                    _cr = torch.matmul(_c.unsqueeze(0), QQQ.T).sum()
                    _s = torch.mul(QQQ, CRS[:, 2])

                    # 计算每一行的最大值的最大值
                    max_values, _ = torch.max(_s, dim=1)
                    max_of_max_values = torch.max(max_values)
                    column_sums = torch.sum(_s, dim=0)
                    max_of_column_sums = torch.max(column_sums)
                    return _cr, _s, max_of_max_values, max_of_column_sums


                res_p = target(Q)
                if res_p[0] >= task / SCALEMAXTASK and res_p[2] <= (loss_rsecurity_T / 100) and res_p[3] <= (
                        loss_csecurity_T / 100):
                    # print(task / max_task, res_p[0], res_p[2], res_p[3])
                    # print(task, loss_rsecurity_T / 100, loss_csecurity_T / 100)
                    # print(res_p[0], res_p[2], res_p[3])
                    have_satisfied = True

            if have_satisfied:
                voxel_x = min((loss_rsecurity_T - min_loss_rsecurity_T) // step_rsecurity, voxels.shape[0] - 1)
                voxel_y = min((loss_csecurity_T - min_loss_csecurity_T) // step_csecurity, voxels.shape[1] - 1)
                voxel_z = min((task - min_task) // step_Task, voxels.shape[2] - 1)
                # 设置体素数组中对应位置为 True
                voxels[voxel_x, voxel_y, voxel_z] = True
                color_index = int((task - min_task) / (max_task - min_task) * (K - 1))
                colors[voxel_x, voxel_y, voxel_z] = colors_list[color_index]
                Q_mean = torch.mean(Q, dim=0).detach().cpu().numpy().tolist()
                q_record_by_capacity[task].append(Q_mean)
            X.append(x)
            Y.append(y)
            Z.append(z)
json_filename = "voxel_data2659.json"

# ------------- 保存数据到JSON文件 -------------
data_to_save = {
    "voxels": [],  # 存储体素索引
    "colors": [],  # 存储颜色数据
    "coordinates": []  # 存储X, Y, Z
}

for x_idx in range(voxels.shape[0]):
    for y_idx in range(voxels.shape[1]):
        for z_idx in range(voxels.shape[2]):
            if voxels[x_idx, y_idx, z_idx]:  # 仅存储满足条件的体素
                data_to_save["voxels"].append([x_idx, y_idx, z_idx])
                data_to_save["colors"].append(colors[x_idx, y_idx, z_idx])
                data_to_save["coordinates"].append([X[x_idx], Y[y_idx], Z[z_idx]])

# 将数据写入JSON文件
with open(json_filename, "w") as json_file:
    json.dump(data_to_save, json_file, indent=4)

print(f"Data saved to {json_filename}")

# ------------- 读取JSON并重新绘图 -------------
# 读取JSON文件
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
ax.voxels(voxels, facecolors=colors, edgecolor=(0, 0, 0, 0.5))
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
plt.savefig("voxel_plot1.pdf", format="pdf", dpi=1300)
plt.show()

final_result = {}
for task, q_list in q_record_by_capacity.items():
    q_array = np.array(q_list)  # 形状: [M, N]
    mean_vector = np.min(q_array, axis=0).tolist()
    final_result[str(task)] = mean_vector

# 输出 JSON 文件
with open("capacity_q_mean.json", "w") as f:
    json.dump(final_result, f, indent=4)
