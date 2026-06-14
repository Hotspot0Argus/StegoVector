import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.lines as mlines
# 加载数据
df = pd.read_csv('./experiment_results1.csv')

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 1300

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Calibri']

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False

# 创建一个 3D 图形
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_box_aspect((1.4, 1.4, 0.7))
# 绘制目标值散点
ax.scatter(df['target_row_s'], df['target_col_s'], df['target_cr'], s=50, c='b', marker='o', label='Random Selected')

# 绘制结果值散点
ax.scatter(df['result_row_s'], df['result_col_s'], df['result_cr'], s=50, c='black', marker='o', label='Our Method')

# 绘制目标值投影
ax.scatter(df['target_row_s'], df['target_col_s'], 0, s=80, c='y', marker='+', alpha=0.6)
ax.scatter(df['target_row_s'], 0, df['target_cr'], s=80, c='y', marker='+', alpha=0.6)
ax.scatter(0, df['target_col_s'], df['target_cr'], s=80, c='y', marker='+', alpha=0.6)

# 绘制结果值投影
ax.scatter(df['result_row_s'], df['result_col_s'], s=80, c='r', marker='+', alpha=0.6)
ax.scatter(df['result_row_s'], 0, df['result_cr'], s=80, c='r', marker='+', alpha=0.6)
ax.scatter(0, df['result_col_s'], df['result_cr'], s=80, c='r', marker='+', alpha=0.6)

ax.set_xlabel('Per-slot Leakage $L_{slot}$', fontsize=18, labelpad=10)
ax.set_ylabel('Per-channel Leakage $L_{channel}$', fontsize=18, labelpad=10)
ax.set_zlabel('Capacity(KB)', fontsize=18, labelpad=10)
# ax.set_title('目标值与编排结果值散点图及投影', fontsize=16)

# 设置坐标轴刻度字体大小
ax.tick_params(axis='x', labelsize=18)
ax.tick_params(axis='y', labelsize=18)
ax.tick_params(axis='z', labelsize=18)
from matplotlib.ticker import MaxNLocator

ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
# ax.set_title('Scatter Plot and Projections of Target Values and Orchestration Values')

# 创建自定义图例项目
yellow_cross = mlines.Line2D([], [], color='y', marker='+', linestyle='None',
                             markersize=10, label='A (Target Projection)')
red_cross = mlines.Line2D([], [], color='r', marker='+', linestyle='None',
                          markersize=10, label='B (Result Projection)')

# 添加原始图例和新图例项
handles, labels = ax.get_legend_handles_labels()
handles.extend([yellow_cross, red_cross])
labels.extend(['Projections of Random Selected', 'Projections of Our Method'])

ax.legend(
    handles=handles,
    labels=labels,
    prop={'size': 18},
    ncol=2,
    bbox_to_anchor=(0.5, 0.9),
    loc='upper center'
)
# 添加图例
# ax.legend(prop={'size': 18}, bbox_to_anchor=(1.1, 1))

# 设置视角
ax.view_init(elev=35, azim=45)

# plt.show()
plt.savefig('3d_scatter_plot.pdf', format='pdf')
# 比较结果值和目标值的大小
comparison = df['result_cr'] > df['target_cr']

# 计算结果值大于目标值的比例
proportion = comparison.sum() / len(comparison)

print(f'结果值大于目标值的比例为: {proportion * 100:.2f}%')
