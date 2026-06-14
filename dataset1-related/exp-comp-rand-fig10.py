import copy
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import json
import csv
import copy
import matplotlib.pyplot as plt


def run_one_test(N, T, fill_value):
    volue_parameter = 200

    K = np.random.randint(1, 5)

    # 初始化全为 fill_value 的矩阵
    Q_stand = torch.zeros((T, N), dtype=torch.float32)

    # 随机选择一部分索引，将这些位置填充为 K
    num_elements_to_fill = np.random.randint(1, T * N // 2)  # 控制填充的比例
    indices = random.sample(range(T * N), num_elements_to_fill)

    # 将选中的位置填充为 K
    for idx in indices:
        row, col = divmod(idx, N)
        Q_stand[row, col] = 1

    perfect = 0
    acceptable = 0
    fail = 0
    counter = 0
    CRS = np.array([
        [106 * 0.00732 / volue_parameter, 0.96, 0.037],
        [147 * 0.00732 / volue_parameter, 0.96, 0.032],
        [193 * 0.00732 / volue_parameter, 0.95, 0.031],
        [246 * 0.00732 / volue_parameter, 0.96, 0.03],
        [98.44 * 0.00732 / volue_parameter, 0.9602, 0.031],
        [300.53 * 0.00732 / volue_parameter, 0.86, 0.1],
        [190.13 * 0.00732 / volue_parameter, 0.8804, 0.1041],
    ], dtype=np.float32)
    CRS = torch.from_numpy(CRS).to(torch.float32)
    res_T = None
    res_p = None

    for i in range(100):
        if perfect >= 1 or acceptable >= 1:
            break
        counter += 1
        _ = torch.rand(T, N)
        assert (_ >= 0).all()
        Q = nn.Parameter(copy.deepcopy(_))
        eps = torch.Tensor([1e-5])

        column_starts = torch.asarray([4, 1, 3, 3, 3, 6, 9]).float()
        column_increments = torch.asarray([5, 3, 5, 2, 2, 9, 15]).float()
        row_multipliers = torch.zeros(T, N)

        row_multipliers[0] = column_starts
        for i in range(1, T):
            row_multipliers[i] = row_multipliers[i - 1] + column_increments

        def target(QQQ):
            _c = CRS[:, 0] * CRS[:, 1]
            _cr = torch.matmul(_c.unsqueeze(0), QQQ.T).sum()
            _s = torch.mul(QQQ, CRS[:, 2])
            transport_cost = (QQQ * row_multipliers).sum()
            max_values, _ = torch.max(_s, dim=1)
            max_of_max_values = torch.max(max_values)
            column_sums = torch.sum(_s, dim=0)
            max_of_column_sums = torch.max(column_sums)
            return _cr, _s, max_of_max_values, max_of_column_sums, transport_cost

        res_T = target(Q_stand)

        tc = res_T[0]
        row_s = res_T[2]
        col_s = res_T[3]
        cost = res_T[4]

        def logistic(N):
            L = 5
            k = 0.0003
            N0 = 10000
            return L / (1 + torch.exp(-k * (N - N0)))

        def calc_usage():
            _c = CRS[:, 0] * CRS[:, 1]
            _cr = torch.matmul(_c.unsqueeze(0), Q.T).sum()
            _s = torch.mul(Q, CRS[:, 2])

            max_values, _ = torch.max(_s, dim=1)
            _row_s = torch.max(max_values)
            column_sums = torch.sum(_s, dim=0)
            _col_s = torch.max(column_sums)
            transport_cost = logistic((abs(cost - Q * row_multipliers).sum()))
            loss_capacity = torch.relu(tc - _cr)
            loss_rsecurity = torch.relu(_row_s - row_s)
            loss_csecurity = torch.relu(_col_s - col_s)
            return loss_capacity, loss_rsecurity, loss_csecurity, transport_cost

        optimizer = optim.Adam([Q], lr=0.05)

        _loss_step = []

        def _f(a):
            return float(a.detach().numpy())

        for _step in range(100):
            optimizer.zero_grad()
            loss_capacity, loss_rsecurity, loss_csecurity, transport_cost = calc_usage()
            loss = loss_csecurity + loss_capacity + loss_rsecurity
            loss.backward()
            optimizer.step()

            Q.data = torch.clamp(Q.data, min=0, max=1)
            _loss_step.append(_f(loss))

        res_p = target(Q)

        np.set_printoptions(precision=3, suppress=True)
        Q_np = Q.detach().numpy()

        l1 = torch.sum(torch.all(Q_stand <= 0.001, dim=1)).item()
        l2 = torch.sum(torch.all(Q.detach() <= 0.001, dim=1)).item()

        if res_p[0] >= res_T[0] and res_p[4] <= res_T[4] and res_p[2] <= res_T[2] and res_p[3] <= res_T[3]:
            perfect += 1
        elif res_p[0] >= res_T[0] and res_p[2] <= res_T[2] and res_p[3] <= res_T[3]:
            acceptable += 1
        else:
            fail += 1

        if perfect + acceptable > 0:
            print("目标值", res_T[0], res_T[2], res_T[3], res_T[4])
            print("结果值", res_p[0], res_p[2], res_p[3], res_p[4])
            print(Q_stand)
            print(Q_np)

    return perfect, acceptable, fail, counter, Q_stand.numpy(), res_T, res_p


def save_to_csv(filename, data):
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        # 写入表头
        writer.writerow([
            "fill_value", "iteration", "perfect", "acceptable", "fail", "counter",
            "target_cr", "target_row_s", "target_col_s", "target_cost",
            "result_cr", "result_row_s", "result_col_s", "result_cost"
        ])
        # 写入数据
        for row in data:
            writer.writerow(row)


def save_statistics_to_csv(filename, data):
    fill_values = set(row[0] for row in data)  # 获取不同的 fill_value
    statistics = []

    for fill_value in fill_values:
        filtered_data = [row for row in data if row[0] == fill_value]
        result_cr_values = np.array([row[10] for row in filtered_data])
        result_row_s_values = np.array([row[11] for row in filtered_data])
        result_col_s_values = np.array([row[12] for row in filtered_data])

        statistics.append([
            fill_value,
            np.mean(result_cr_values), np.std(result_cr_values),
            np.mean(result_row_s_values), np.std(result_row_s_values),
            np.mean(result_col_s_values), np.std(result_col_s_values)
        ])

    with open("experiment_results_stats111.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "fill_value",
            "mean_result_cr", "std_result_cr",
            "mean_result_row_s", "std_result_row_s",
            "mean_result_col_s", "std_result_col_s"
        ])
        writer.writerows(statistics)


if __name__ == '__main__':
    N = 7
    T = 20

    fill_values = [0.1]
    results = {}
    all_results = []
    for fill_value in fill_values:
        print("fill_value", fill_value)
        print(f"Running test with Q_stand filled with {fill_value}")
        perfects, acceptables, counters, Qs = [], [], [], []

        for i in range(50):
            print(f"Iteration {i}")
            perfect, acceptable, fail, counter, q, res_T, res_p = run_one_test(N, T, fill_value)
            target_cr, target_row_s, target_col_s, target_cost = res_T[0].item(), res_T[2].item(), res_T[3].item(), \
                res_T[
                    4].item()
            result_cr, result_row_s, result_col_s, result_cost = res_p[0].item(), res_p[2].item(), res_p[3].item(), \
                res_p[
                    4].item()
            all_results.append([
                fill_value, i, perfect, acceptable, fail, counter,
                target_cr * 200, target_row_s, target_col_s, target_cost,
                result_cr * 200, result_row_s, result_col_s, result_cost
            ])
        results[f"fill_{fill_value}"] = {
            "perfects": perfects,
            "acceptables": acceptables,
            "counters": counters,
            "Qs": Qs
        }

    save_to_csv("experiment_results1.csv", all_results)
    save_statistics_to_csv("experiment111111_results_stats.csv", all_results)
