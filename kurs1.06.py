import pandas as pd
import numpy as np
import random
import sys
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

sys.setrecursionlimit(5000)

machines = [
    {"id": "M1",  "cpu_ghz": 3.5, "cores": 8,  "ram_gb": 32, "has_gpu": False, "arch": "x86"},
    {"id": "M2",  "cpu_ghz": 2.0, "cores": 4,  "ram_gb": 16, "has_gpu": False, "arch": "ARM"},
    {"id": "M3",  "cpu_ghz": 2.8, "cores": 6,  "ram_gb": 32, "has_gpu": False, "arch": "x86"},
    {"id": "M4",  "cpu_ghz": 3.0, "cores": 8,  "ram_gb": 64, "has_gpu": True,  "arch": "x86"},
    {"id": "M5",  "cpu_ghz": 2.5, "cores": 4,  "ram_gb": 8,  "has_gpu": False, "arch": "ARM"},
    {"id": "M6",  "cpu_ghz": 3.8, "cores": 12, "ram_gb": 64, "has_gpu": True,  "arch": "x86"},
    {"id": "M7",  "cpu_ghz": 1.8, "cores": 2,  "ram_gb": 8,  "has_gpu": False, "arch": "ARM"},
    {"id": "M8",  "cpu_ghz": 3.2, "cores": 8,  "ram_gb": 32, "has_gpu": False, "arch": "x86"},
    {"id": "M9",  "cpu_ghz": 2.2, "cores": 4,  "ram_gb": 16, "has_gpu": False, "arch": "ARM"},
    {"id": "M10", "cpu_ghz": 2.6, "cores": 6,  "ram_gb": 16, "has_gpu": True,  "arch": "x86"}
]
machines_df = pd.DataFrame(machines)

job_profiles = {
    "render":    {"gpu_speedup": 5.0, "data_exp": 1.5, "parallel": True},
    "compress":  {"gpu_speedup": 1.0, "data_exp": 2.0, "parallel": False},
    "train":     {"gpu_speedup": 8.0, "data_exp": 1.2, "parallel": True},
    "inference": {"gpu_speedup": 3.0, "data_exp": 0.8, "parallel": False},
    "simulate":  {"gpu_speedup": 1.0, "data_exp": 1.0, "parallel": True},
}

JOB_BASE_TIMES = {
    "render":    300,
    "compress":  120,
    "train":    1200,
    "inference":  20,
    "simulate":  600,
}

def true_execution_time(task: dict, machine: dict) -> float:
    jtype = task["job_type"]
    prof = job_profiles[jtype]
    t = JOB_BASE_TIMES[jtype] * task["complexity"]
    data_mb = task["input_mb"]
    if data_mb <= 500:
        t *= 1.0 + prof["data_exp"] * (data_mb / 500)
    else:
        t *= 1.0 + prof["data_exp"] * (data_mb / 500) ** 1.2
    if machine["arch"] == "ARM":
        t *= 1.25
    if machine["has_gpu"] and prof["gpu_speedup"] > 1.0:
        t /= prof["gpu_speedup"]
    ref_freq = 3.0
    t *= (ref_freq / machine["cpu_ghz"]) ** 1.05
    if prof["parallel"]:
        cores = machine["cores"]
        t /= cores ** 0.7
    if task.get("hidden_lib") == 2:
        t *= 1.2
    noise_std = 0.08 * t
    t += np.random.normal(0, noise_std)
    return max(1.0, t)

N_SAMPLES = 15000
rows = []

for _ in range(N_SAMPLES):
    machine = machines_df.sample(1).iloc[0].to_dict()
    job_type = np.random.choice(list(job_profiles.keys()))
    complexity = np.random.uniform(0.3, 3.0)
    input_mb   = np.random.exponential(300) + 50
    hidden_lib = np.random.choice([1, 2], p=[0.8, 0.2])

    task = {
        "job_type":  job_type,
        "complexity": complexity,
        "input_mb":  input_mb,
        "hidden_lib": hidden_lib
    }

    true_time = true_execution_time(task, machine)

    rows.append({
        "job_type":    job_type,
        "complexity":  complexity,
        "input_mb":    input_mb,
        "cpu_ghz":     machine["cpu_ghz"],
        "cores":       machine["cores"],
        "ram_gb":      machine["ram_gb"],
        "has_gpu":     machine["has_gpu"],
        "arch":        machine["arch"],
        "true_duration": true_time
    })

logs_df = pd.DataFrame(rows)
print("Сгенерировано записей:", len(logs_df))

feature_columns = ["job_type", "complexity", "input_mb", "cpu_ghz",
                   "cores", "ram_gb", "has_gpu", "arch"]

X = logs_df[feature_columns]
y = logs_df["true_duration"]

X_encoded = pd.get_dummies(X, columns=["job_type", "arch"], drop_first=True, dtype=float)
feature_cols = X_encoded.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2
)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

xgb = XGBRegressor(n_estimators=150, learning_rate=0.1, max_depth=5)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)

def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name}: MAE = {mae:.2f} сек, RMSE = {rmse:.2f} сек")

evaluate(y_test, lr_preds, "Linear Regression")
evaluate(y_test, xgb_preds, "XGBoost")

N_TEST_TASKS = 2000
test_tasks = []

for _ in range(N_TEST_TASKS):
    job_type = np.random.choice(list(job_profiles.keys()))
    complexity = np.random.uniform(0.3, 3.0)
    input_mb   = np.random.exponential(300) + 50
    test_tasks.append({
        "job_type": job_type,
        "complexity": complexity,
        "input_mb": input_mb
    })

n_machines = len(machines_df)
prediction_rows = []

for task in test_tasks:
    for machine in machines_df.to_dict('records'):
        prediction_rows.append({
            "job_type": task["job_type"],
            "complexity": task["complexity"],
            "input_mb": task["input_mb"],
            "cpu_ghz": machine["cpu_ghz"],
            "cores": machine["cores"],
            "ram_gb": machine["ram_gb"],
            "has_gpu": machine["has_gpu"],
            "arch": machine["arch"]
        })

df_all = pd.DataFrame(prediction_rows)
df_enc_all = pd.get_dummies(df_all, columns=["job_type", "arch"], dtype=float)
df_enc_all = df_enc_all.reindex(columns=feature_cols, fill_value=0)

preds_xgb = xgb.predict(df_enc_all)
pred_matrix_xgb = np.maximum(1.0, preds_xgb.reshape((N_TEST_TASKS, n_machines)))

preds_lr = lr.predict(df_enc_all)
pred_matrix_lr = np.maximum(1.0, preds_lr.reshape((N_TEST_TASKS, n_machines)))

num_tasks = N_TEST_TASKS
edge_prob = random.uniform(0.01, 0.15)
data_sizes = np.zeros((num_tasks, num_tasks))
edges = []

for i in range(num_tasks):
    for j in range(i+1, num_tasks):
        if random.random() < edge_prob:
            edges.append((i, j))
            data_sizes[i, j] = test_tasks[i]["input_mb"] * random.uniform(0.5, 2.0)

pred = [[] for _ in range(num_tasks)]
succ = [[] for _ in range(num_tasks)]
for i, j in edges:
    succ[i].append(j)
    pred[j].append(i)

print(f"\nСгенерировано {len(edges)} рёбер (зависимостей).")

rate_matrix = np.full((n_machines, n_machines), 100.0)
np.fill_diagonal(rate_matrix, np.inf)

avg_rate = np.mean([rate_matrix[m][n] for m in range(n_machines) for n in range(n_machines) if m != n])

def heft_schedule(W, data, rate, succ, pred, avg_rate):
    v, p = W.shape
    w_avg = np.mean(W, axis=1)

    c_avg = np.zeros((v, v))
    for i in range(v):
        for j in succ[i]:
            if data[i, j] > 0:
                c_avg[i, j] = data[i, j] / avg_rate

    rank_u = np.full(v, -1.0)
    def compute_rank(i):
        if rank_u[i] >= 0:
            return rank_u[i]
        if not succ[i]:
            rank_u[i] = w_avg[i]
        else:
            max_val = 0.0
            for j in succ[i]:
                val = c_avg[i, j] + compute_rank(j)
                if val > max_val:
                    max_val = val
            rank_u[i] = w_avg[i] + max_val
        return rank_u[i]

    for i in range(v):
        compute_rank(i)

    order = sorted(range(v), key=lambda i: rank_u[i], reverse=True)

    proc_schedule = [[] for _ in range(p)]
    assigned_proc = [-1] * v
    finish_time = [0.0] * v

    def find_earliest_start(proc, duration, data_ready):
        intervals = proc_schedule[proc]
        if not intervals:
            return data_ready
        if data_ready + duration <= intervals[0][0]:
            return data_ready
        candidate = max(data_ready, intervals[0][1])
        for idx in range(len(intervals)-1):
            gap_start = intervals[idx][1]
            gap_end = intervals[idx+1][0]
            if candidate <= gap_start:
                candidate = gap_start
            if candidate + duration <= gap_end:
                return candidate
        return max(candidate, intervals[-1][1])

    for i in order:
        best_proc = -1
        best_eft = float('inf')
        best_start = -1
        for m in range(p):
            data_ready = 0.0
            for pr in pred[i]:
                if assigned_proc[pr] == -1:
                    continue
                proc_pr = assigned_proc[pr]
                if proc_pr == m:
                    comm = 0.0
                else:
                    comm = data[pr, i] / rate[proc_pr, m] if data[pr, i] > 0 else 0.0
                ready_time = finish_time[pr] + comm
                if ready_time > data_ready:
                    data_ready = ready_time
            start = find_earliest_start(m, W[i, m], data_ready)
            eft_candidate = start + W[i, m]
            if eft_candidate < best_eft:
                best_eft = eft_candidate
                best_proc = m
                best_start = start
        
        assigned_proc[i] = best_proc
        finish_time[i] = best_eft
        interval = (best_start, best_eft, i)
        proc_schedule[best_proc].append(interval)
        proc_schedule[best_proc].sort(key=lambda x: x[0])

    makespan = max(finish_time)
    return makespan

def cpop_schedule(W, data, rate, succ, pred, avg_rate):
    v, p = W.shape
    w_avg = np.mean(W, axis=1)

    c_avg = np.zeros((v, v))
    for i in range(v):
        for j in succ[i]:
            if data[i, j] > 0:
                c_avg[i, j] = data[i, j] / avg_rate

    rank_u = np.full(v, -1.0)
    def compute_rank_u(i):
        if rank_u[i] >= 0:
            return rank_u[i]
        if not succ[i]:
            rank_u[i] = w_avg[i]
        else:
            max_val = max(c_avg[i, j] + compute_rank_u(j) for j in succ[i])
            rank_u[i] = w_avg[i] + max_val
        return rank_u[i]
    for i in range(v):
        compute_rank_u(i)

    rank_d = np.full(v, 0.0)
    for i in range(v):
        if not pred[i]:
            rank_d[i] = 0.0
        else:
            max_val = 0.0
            for pr in pred[i]:
                comm = c_avg[pr, i] if data[pr, i] > 0 else 0.0
                val = rank_d[pr] + w_avg[pr] + comm
                if val > max_val:
                    max_val = val
            rank_d[i] = max_val

    entry_nodes = [i for i in range(v) if not pred[i]]
    cp_length = max(rank_u[e] for e in entry_nodes) if entry_nodes else 0.0

    is_cpn = [abs(rank_d[i] + rank_u[i] - cp_length) < 1e-6 for i in range(v)]

    best_cpp = -1
    min_cp_time = float('inf')
    for m in range(p):
        total = sum(W[i, m] for i in range(v) if is_cpn[i])
        if total < min_cp_time:
            min_cp_time = total
            best_cpp = m

    order = sorted(range(v), key=lambda i: rank_d[i] + rank_u[i], reverse=True)

    proc_schedule = [[] for _ in range(p)]
    assigned_proc = [-1] * v
    finish_time = [0.0] * v

    def find_earliest_start(proc, duration, data_ready):
        intervals = proc_schedule[proc]
        if not intervals:
            return data_ready
        if data_ready + duration <= intervals[0][0]:
            return data_ready
        candidate = max(data_ready, intervals[0][1])
        for idx in range(len(intervals)-1):
            gap_start = intervals[idx][1]
            gap_end = intervals[idx+1][0]
            if candidate <= gap_start:
                candidate = gap_start
            if candidate + duration <= gap_end:
                return candidate
        return max(candidate, intervals[-1][1])

    for i in order:
        if is_cpn[i]:
            m = best_cpp
            data_ready = 0.0
            for pr in pred[i]:
                if assigned_proc[pr] == -1:
                    continue
                if assigned_proc[pr] == m:
                    comm = 0.0
                else:
                    comm = data[pr, i] / rate[assigned_proc[pr], m] if data[pr, i] > 0 else 0.0
                data_ready = max(data_ready, finish_time[pr] + comm)
            start = find_earliest_start(m, W[i, m], data_ready)
            eft = start + W[i, m]
            assigned_proc[i] = m
            finish_time[i] = eft
            proc_schedule[m].append((start, eft, i))
            proc_schedule[m].sort(key=lambda x: x[0])
        else:
            best_m = -1
            best_eft = float('inf')
            best_start = -1
            for m in range(p):
                data_ready = 0.0
                for pr in pred[i]:
                    if assigned_proc[pr] == -1:
                        continue
                    if assigned_proc[pr] == m:
                        comm = 0.0
                    else:
                        comm = data[pr, i] / rate[assigned_proc[pr], m] if data[pr, i] > 0 else 0.0
                    data_ready = max(data_ready, finish_time[pr] + comm)
                start = find_earliest_start(m, W[i, m], data_ready)
                eft = start + W[i, m]
                if eft < best_eft:
                    best_eft = eft
                    best_m = m
                    best_start = start
            assigned_proc[i] = best_m
            finish_time[i] = best_eft
            proc_schedule[best_m].append((best_start, best_eft, i))
            proc_schedule[best_m].sort(key=lambda x: x[0])

    makespan = max(finish_time)
    return makespan

def min_min_schedule(pred_matrix):
    n_tasks, n_machines = pred_matrix.shape
    ready_times = np.zeros(n_machines)
    schedule = []
    remaining = set(range(n_tasks))
    while remaining:
        best_task = -1
        best_machine = -1
        best_completion = np.inf
        for t in remaining:
            for m in range(n_machines):
                completion = ready_times[m] + pred_matrix[t, m]
                if completion < best_completion:
                    best_completion = completion
                    best_task = t
                    best_machine = m
        start = ready_times[best_machine]
        end = start + pred_matrix[best_task, best_machine]
        schedule.append((best_task, best_machine, start, end))
        ready_times[best_machine] = end
        remaining.remove(best_task)
    return schedule

def max_min_schedule(pred_matrix):
    n_tasks, n_machines = pred_matrix.shape
    ready_times = np.zeros(n_machines)
    schedule = []
    remaining = set(range(n_tasks))
    while remaining:
        task_best_machine = {}
        task_min_completion = {}
        for t in remaining:
            min_comp = np.inf
            best_m = -1
            for m in range(n_machines):
                comp = ready_times[m] + pred_matrix[t, m]
                if comp < min_comp:
                    min_comp = comp
                    best_m = m
            task_best_machine[t] = best_m
            task_min_completion[t] = min_comp
        t = max(remaining, key=lambda x: task_min_completion[x])
        m = task_best_machine[t]
        start = ready_times[m]
        end = start + pred_matrix[t, m]
        schedule.append((t, m, start, end))
        ready_times[m] = end
        remaining.remove(t)
    return schedule

def fcfs_schedule(pred_matrix):
    n_tasks, n_machines = pred_matrix.shape
    ready_times = np.zeros(n_machines)
    schedule = []
    for t in range(n_tasks):
        m = np.argmin(ready_times)
        start = ready_times[m]
        end = start + pred_matrix[t, m]
        schedule.append((t, m, start, end))
        ready_times[m] = end
    return schedule

def round_robin_schedule(pred_matrix):
    n_tasks, n_machines = pred_matrix.shape
    ready_times = np.zeros(n_machines)
    schedule = []
    for t in range(n_tasks):
        m = t % n_machines
        start = ready_times[m]
        end = start + pred_matrix[t, m]
        schedule.append((t, m, start, end))
        ready_times[m] = end
    return schedule

def random_schedule(pred_matrix):
    n_tasks, n_machines = pred_matrix.shape
    ready_times = np.zeros(n_machines)
    schedule = []
    for t in range(n_tasks):
        m = np.random.randint(n_machines)
        start = ready_times[m]
        end = start + pred_matrix[t, m]
        schedule.append((t, m, start, end))
        ready_times[m] = end
    return schedule

def get_makespan(schedule):
    return max(end for _, _, _, end in schedule)

schedulers = {
    "Min-Min": min_min_schedule,
    "Max-Min": max_min_schedule,
    "FCFS": fcfs_schedule,
    "Round Robin": round_robin_schedule,
    "Random": random_schedule,
}

def run_evaluations(matrix, model_name):
    print(f"\n--- Сравнение makespan на основе прогнозов {model_name} ---")
    for name, func in schedulers.items():
        sched = func(matrix)
        ms = get_makespan(sched)
        print(f"{name}: makespan = {ms:.1f} сек")
    
    ms_heft = heft_schedule(matrix, data_sizes, rate_matrix, succ, pred, avg_rate)
    ms_cpop = cpop_schedule(matrix, data_sizes, rate_matrix, succ, pred, avg_rate)
    
    print(f"HEFT: makespan = {ms_heft:.1f} сек")
    print(f"CPOP: makespan = {ms_cpop:.1f} сек")

run_evaluations(pred_matrix_xgb, "XGBoost")
run_evaluations(pred_matrix_lr, "Linear Regression")